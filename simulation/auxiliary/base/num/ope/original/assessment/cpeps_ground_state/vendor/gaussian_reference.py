"""Cheap, reproducible Gaussian spherical cPEPS representation/transfer pilot.

R=1. This tests auxiliary-field compression and exact Gaussian boundary
kernels, NOT a finite-bond cMPS contraction or an interacting Ising spectrum.
All units, tolerances, measured costs and failures are saved with the results.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import resource
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import gammaln, loggamma, logsumexp, roots_jacobi

ROOT = Path(__file__).resolve().parent


def target_alpha(q, cutoff, mass):
    q = np.asarray(q, dtype=float)
    return cutoff * np.sqrt((q + mass**2) / (q + cutoff**2))


def target_defect(q, cutoff, mass):
    """Lambda-alpha, evaluated without subtracting nearly equal numbers."""
    q = np.asarray(q, dtype=float)
    sa, sb = np.sqrt(q + mass**2), np.sqrt(q + cutoff**2)
    return cutoff * (cutoff**2 - mass**2) / (sb * (sb + sa))


def reweight_ir(poles, residues, cutoff, mass):
    """Positive entropy tilt: impose alpha(0)=m and the exact UV moment.

    Pole placement is the only distinction between the two tested families.
    No many-body energies or conformal dimensions enter this construction.
    """
    moment = cutoff * (cutoff**2 - mass**2) / 2
    if len(poles) == 1:
        return np.array([moment / (cutoff - mass)]), np.array([moment])
    target = (cutoff - mass) / moment
    x = 1 / poles
    center, span = (x.min() + x.max()) / 2, x.max() - x.min()
    xscaled, tscaled = (x - center) / span, (target - center) / span
    if not xscaled.min() < tscaled < xscaled.max():
        raise ValueError("Chosen poles cannot satisfy both positive moments")
    logw = np.log(residues)

    def weights(t):
        z = logw + t * xscaled
        return np.exp(z - logsumexp(z))

    def defect(t):
        return float(weights(t) @ xscaled - tscaled)

    left, right = -1., 1.
    for _ in range(60):
        if defect(left) <= 0 <= defect(right):
            break
        left *= 2
        right *= 2
    else:
        raise RuntimeError("Could not bracket IR moment tilt")
    t = brentq(defect, left, right, xtol=1e-13, rtol=1e-14)
    w = weights(t)
    w /= w.sum()
    return poles, moment * w


def auxiliary_fields(D, cutoff, mass, placement, repair=False):
    """Positive quadrature of an exact Stieltjes representation.

    rho(t) = Lambda/pi sqrt((t-m^2)/(Lambda^2-t)).
    Linear versus logarithmic mass-squared coordinates; both match UV and IR.
    """
    a, b = mass**2, cutoff**2
    x, w = roots_jacobi(D, -.5, .5)
    if placement == "linear":
        poles = a + (b-a) * (x+1) / 2
        residues = cutoff * (b-a) / (2*np.pi) * w
    elif placement == "logarithmic":
        h = np.log(b/a)
        poles = a * np.exp(h*(x+1)/2)
        extra = cutoff/np.pi * poles*h/2 * np.sqrt(
            (poles-a)/(b-poles) * (1-x)/(1+x))
        residues = w * extra
    else:
        raise ValueError(placement)
    if repair and D > 1:
        # At very small D logarithmic quadrature may omit the upper UV end.
        # Add support across the required inverse-mass mean, then reweight.
        required_pole = cutoff*(cutoff+mass)/2
        if poles.max() <= required_pole:
            poles[-1] = (required_pole+b)/2
        if poles.min() >= required_pole:
            poles[0] = (required_pole+a)/2
    return reweight_ir(poles, residues, cutoff, mass)


def kernel(q, cutoff, poles, residues):
    q = np.asarray(q, dtype=float)
    return cutoff - np.sum(residues / (q[..., None]+poles), axis=-1)


def kernel_error(q, cutoff, mass, poles, residues):
    q = np.asarray(q, dtype=float)
    return target_defect(q, cutoff, mass) - np.sum(
        residues/(q[..., None]+poles), axis=-1)


def energy_error(cutoff, mass, poles, residues, lmax):
    """Exact Gaussian variational excess energy through lmax, all m included."""
    total = 0.
    for start in range(0, lmax+1, 4096):
        ell = np.arange(start, min(start+4096, lmax+1), dtype=float)
        q = ell*(ell+1)
        beta = kernel(q, cutoff, poles, residues)
        if np.any(beta <= 0):
            raise ValueError("Non-normalizable Gaussian kernel")
        delta = kernel_error(q, cutoff, mass, poles, residues)
        total += np.sum((2*ell+1) * (1+q/cutoff**2)*delta**2/(4*beta))
    return float(total)


def energy_tail_bound(cutoff, mass, lmax):
    """Conservative continuum tail bound for positive, UV-matched measures.

    For q >= Lambda^2, beta>=Lambda/2 and |delta alpha|<=M(b-a)/q^2.
    The monotone angular sum is bounded by its integral from lmax to infinity.
    """
    assert lmax*(lmax+1) >= cutoff**2
    a, b = mass**2, cutoff**2
    moment = cutoff*(b-a)/2
    return float(moment**2*(b-a)**2/cutoff**3 /
                 (2*(lmax*(lmax+1))**2))


def cap_kernel(n, mass_squared):
    """North-cap Dirichlet-to-Neumann kernel at the equator, radius one.

    P_n = y'(0)/y(0), y''=(n^2+mu^2 sech^2 u)y,
    regular at u=-infinity. Closed form from associated Legendre functions.
    """
    n, mass_squared = np.broadcast_arrays(np.asarray(n, float),
                                          np.asarray(mass_squared, float))
    degree = -.5 + np.sqrt(.25-mass_squared+0j)
    logratio = (loggamma((1-degree+n)/2) + loggamma(1+(degree+n)/2)
                - loggamma((2-degree+n)/2) - loggamma((1+degree+n)/2))
    p = -(degree-n) * np.exp(logratio)
    if np.max(np.abs(p.imag)/(1+np.abs(p.real))) > 2e-10:
        raise ArithmeticError("Cap kernel lost reality")
    return p.real


def cap_ode_check():
    ns = np.array([0, 1, 2, 8], dtype=float)
    masses2 = np.array([.01, .25, 1., 10., 100.])
    n, mu = np.meshgrid(ns, masses2)
    n, mu = n.ravel(), mu.ravel()
    u0 = -15.
    initial = n + 2*mu*np.exp(2*u0)/(n+1)

    def rhs(u, p):
        return n*n + mu/np.cosh(u)**2 - p*p

    started = time.perf_counter()
    sol = solve_ivp(rhs, (u0, 0.), initial, method="DOP853",
                    rtol=2e-11, atol=2e-12)
    if not sol.success:
        raise RuntimeError(sol.message)
    exact = cap_kernel(n, mu)
    return {"max_relative_error":float(np.max(np.abs(sol.y[:,-1]/exact-1))),
            "wall_seconds":time.perf_counter()-started,
            "rhs_evaluations":sol.nfev,"modes":len(n)}


def sphere_equator_green(n, masses_squared, lmax):
    """Independent spherical-harmonic sum for a normalized circle Fourier mode."""
    ell = np.arange(n, lmax+1, 2, dtype=float)
    p, t = (ell-n)/2, (ell+n)/2
    log_weight = (np.log((2*ell+1)/(2*np.pi)) + gammaln(p+.5)
                  +gammaln(t+.5)-gammaln(p+1)-gammaln(t+1))
    return np.sum(np.exp(log_weight)[:,None] /
                  (ell[:,None]*(ell[:,None]+1)+masses_squared), axis=0)


def boundary_pilot():
    cutoff, mass, D = 16., .5, 8
    poles, residues = auxiliary_fields(D, cutoff, mass, "logarithmic")
    c = np.sqrt(residues)
    # Integrating the physical Phi in bra*ket gives symmetric/antisymmetric
    # auxiliary mass blocks M^2-cc^T/Lambda and M^2.
    symmetric = np.diag(poles) - np.outer(c,c)/cutoff
    eigenvalues = np.r_[np.linalg.eigvalsh(symmetric), poles]
    if eigenvalues.min() <= 0:
        raise ValueError("Auxiliary norm is not positive")
    ns = np.array([0,1,2,4,8,16,32])
    started = time.perf_counter()
    caps = cap_kernel(ns[:,None], eigenvalues[None,:])
    exact = 1/(2*caps)
    cap_seconds = time.perf_counter()-started
    started = time.perf_counter()
    L1, L2 = 8192, 16384
    # Leading omitted tail = 1/(pi L). Richardson cancels that term.
    direct1 = np.array([sphere_equator_green(n,eigenvalues,L1) for n in ns])
    direct2 = np.array([sphere_equator_green(n,eigenvalues,L2) for n in ns])
    extrapolated = 2*direct2-direct1
    return {"cutoff":cutoff,"mass":mass,"D":D,
            "double_layer_auxiliary_fields":2*D,
            "mass_squared_min":float(eigenvalues.min()),
            "mass_squared_max":float(eigenvalues.max()),
            "cap_wall_seconds":cap_seconds,
            "harmonic_check_wall_seconds":time.perf_counter()-started,
            "cap_evaluations":int(caps.size),
            "max_relative_harmonic_discrepancy":float(np.max(
                np.abs(extrapolated/exact-1))),
            "modes":ns.tolist(),"mass_eigenvalues":eigenvalues.tolist(),
            "cap_kernels":caps.tolist(),"equator_covariances":exact.tolist(),
            "lmax_harmonic_checks":[L1,L2],
            "note":"Exact Gaussian transfer benchmark; no cMPS compression yet."}


def boundary_reference_diagnostic(boundary):
    masses2=np.array(boundary["mass_eigenvalues"])
    n=np.arange(257)[:,None]
    p=cap_kernel(n,masses2[None,:])
    omega=np.sqrt(n*n+masses2[None,:])
    occupation=(p-omega)**2/(4*p*omega)
    degeneracy=np.where(n[:,0]==0,1,2)
    total_by_n=(degeneracy[:,None]*occupation).sum(axis=1)
    ns=np.array([8,16,32,64.])
    pp=cap_kernel(ns,1.); ww=np.sqrt(ns*ns+1)
    return {"reference":"cylinder free vacuum, omega_n=sqrt(n^2+mu^2)",
            "total_reference_particles_n_le_256":float(total_by_n.sum()),
            "n0_particles":float(total_by_n[0]),
            "n0_fraction":float(total_by_n[0]/total_by_n.sum()),
            "particles_n_gt_8":float(total_by_n[9:].sum()),
            "nmax":256,"occupation_by_n":total_by_n.tolist(),
            "mu2_1_n":ns.tolist(),
            "mu2_1_occupation":((pp-ww)**2/(4*pp*ww)).tolist(),
            "mu2_1_asymptotic":(1/(64*ns**8)).tolist(),
            "warning":"Gaussian reference occupation is not a finite-cMPS bond dimension or an entanglement bound."}


def main():
    started = time.perf_counter()
    mass = .5  # positive conformal-curvature mass; no free zero-mode singularity
    rows = []
    for cutoff in [2.,4.,8.,16.,32.,64.]:
        for placement in ["linear", "logarithmic"]:
            for D in [1,2,4,8,16,32,64]:
                tick = time.perf_counter()
                try:
                    poles, residues = auxiliary_fields(D,cutoff,mass,placement)
                    ell = np.arange(0, int(100*cutoff)+1, dtype=float)
                    q = ell*(ell+1)
                    relative = np.abs(kernel_error(q,cutoff,mass,poles,residues)
                                      /target_alpha(q,cutoff,mass))
                    worst = int(np.argmax(relative))
                    qprobe = np.r_[0.,np.geomspace(1e-8,1e6*cutoff**2,2000)]
                    continuous = np.max(np.abs(kernel_error(
                        qprobe,cutoff,mass,poles,residues)/target_alpha(
                            qprobe,cutoff,mass)))
                    lmax = max(512, int(32*cutoff**2))
                    excess = energy_error(cutoff,mass,poles,residues,lmax)
                    M = cutoff*(cutoff**2-mass**2)/2
                    rows.append({"cutoff":cutoff,"mass":mass,"D":D,
                                 "placement":placement,"status":"ok",
                                 "max_sphere_kernel_relative_error":float(relative[worst]),
                                 "worst_ell":worst,
                                 "max_continuous_kernel_relative_error":float(continuous),
                                 "excess_energy":excess,"energy_lmax":lmax,
                                 "energy_tail_upper_bound":energy_tail_bound(cutoff,mass,lmax),
                                 "ir_relative_error":float(abs(kernel(0,cutoff,poles,residues)/mass-1)),
                                 "uv_moment_relative_error":float(abs(residues.sum()/M-1)),
                                 "poles":poles.tolist(),"residues":residues.tolist(),
                                 "wall_seconds":time.perf_counter()-tick})
                except (ValueError, RuntimeError) as err:
                    rows.append({"cutoff":cutoff,"D":D,"placement":placement,
                                 "status":"failed","reason":str(err),
                                 "wall_seconds":time.perf_counter()-tick})
        best = [r for r in rows if r["cutoff"]==cutoff and r["status"]=="ok"]
        print(json.dumps({"cutoff_done":cutoff,"best_error":min(
            r["max_sphere_kernel_relative_error"] for r in best)}),flush=True)
    cutoff = 4.
    poles,residues=auxiliary_fields(8,cutoff,mass,"logarithmic")
    limits = [16,32,64,128,256,512,1024,2048,4096,8192,16384]
    uv_demo = {"cutoff":cutoff,"mass":mass,"D":8,"lmax":limits,
               "matched":[energy_error(cutoff,mass,poles,residues,L) for L in limits],
               "mismatched":[energy_error(cutoff,mass,poles,.9*residues,L) for L in limits],
               "mismatch_fraction":-.1,
               "predicted_log_slope":float((.1*residues.sum())**2/(2*cutoff**3))}
    uv_demo["measured_log_slope"]=(uv_demo["mismatched"][-1]-
        uv_demo["mismatched"][-2])/np.log(limits[-1]/limits[-2])
    ode=cap_ode_check()
    boundary=boundary_pilot()
    reference=boundary_reference_diagnostic(boundary)
    result={"model":"Gaussian magic regulator on round S2, R=1",
            "mass_convention":"mR=1/2, positive curvature mass",
            "not_claimed":["finite-bond boundary cMPS", "interacting Ising", "new Gaussian CTNS theorem"],
            "rows":rows,"uv_matching_demo":uv_demo,"cap_ode_check":ode,
            "boundary":boundary,
            "boundary_reference_diagnostic":reference,
            "total_wall_seconds":time.perf_counter()-started,
            "peak_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
            "thread_environment":{x:os.environ.get(x) for x in
                ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"]}}
    (ROOT/"gaussian_results.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:result[k] for k in ["total_wall_seconds","peak_rss_mib",
                     "cap_ode_check"]}),flush=True)


if __name__=="__main__":
    main()
