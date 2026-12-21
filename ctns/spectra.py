"""Physical-field sampling, the curvature fit, and the two-parameter variant."""
import numpy as np
from scipy.linalg import solve
from scipy.optimize import least_squares
from scipy.special import softmax

from . import scalar
from .core import check, jack, linear_fit, load, read_csv, save_csv, save_json, se
from .ritz import energies, mass_root


def fit_masses(data, output):
    rows = []
    for r, cutoff in [(2.,24), (2.5,30), (3.,72), (3.5,42), (4.,72)]:
        mass, error, n = mass_root(data / "mass", r)
        rows.append(dict(R=r, K=17, N=n, mass=mass, mass_se=error, cutoff=cutoff))
    save_csv(output / "sphere_K17.csv", rows)
    radii, y, errors = [np.array([row[k] for row in rows]) for k in ("R","mass","mass_se")]
    beta, cov, _, chi2 = linear_fit(radii, y, errors)
    out = dict(radii=radii, M=beta[0], c=beta[1], M_se=np.sqrt(cov[0,0]),
               c_se=np.sqrt(cov[1,1]), covariance=cov, chi2=chi2, dof=len(rows)-2,
               torus_m=beta[0], torus_m_se=np.sqrt(cov[0,0]))
    save_json(output / "fit.json", out)
    return out


def sphere_spectrum(matrices, fixed=False):
    """Axes are block, (2J + odd), operator, row, column. Block zero in
    the returned array is the full estimate. Normalize every deletion by
    its own J=2 even gap.
    """
    h = jack(matrices)
    if fixed:
        h[:,0] = h[:,14]  # the basis that includes the exact trial vacuum first
        h = h[:,:14]
    s, hamiltonian = h[:,:,0], h[:,:,1]
    b = np.linalg.inv(np.linalg.cholesky(s))
    a = b @ hamiltonian @ b.swapaxes(-1,-2)
    a = (a + a.swapaxes(-1,-2)) / 2
    if fixed:
        a[:,0,1:,0] = 0
        a[:,0,0,1:] = 0
    eigenvalues = np.linalg.eigvalsh(a)
    if fixed:
        np.testing.assert_allclose(eigenvalues[:,0,0], a[:,0,0,0])
    gaps = eigenvalues - eigenvalues[:,0,0,None,None]
    return 3*gaps / gaps[:,4,0,None,None]


def assigned_levels(labels, dims, fixed):
    rows = []
    for ref in labels:
        index = 2*int(ref["J"]) + int(ref["parity"] == "odd")
        rank = int(ref["rank"]) - int(index != 0)
        x = dims[:,index,rank]
        if fixed:
            row = dict(ref, fixed=x[0], fixed_se=se(x))
        else:
            row = dict(ref, dimension=x[0], sampling_se=se(x),
                       relative=100*(x[0]/float(ref["CFT"])-1))
        rows.append(row)
    check(len(rows)==38, "Missing CFT assignment")
    return rows


def sphere(data, output, refs, labels):
    blocks = load(data / "sphere/blocks.npz")
    keys = [f"{j}{p}" for j in range(7) for p in (0,1)]
    matrices = np.stack([blocks[k][:,:2] for k in keys], axis=1)
    check(matrices.shape==(48,14,2,8,8), "Unexpected sphere blocks")
    dims = sphere_spectrum(matrices)
    save_csv(output / "tower.csv", assigned_levels(labels, dims, False))
    obs = scalar.statistics(matrices, blocks["ins"])
    scalars = []
    for name, ref in refs.items():
        x = obs[name]
        scalars.append(dict(observable=name, estimate=x[0], sampling_se=se(x),
                            bootstrap=ref, signed_relative_percent=100*(x[0]/ref-1)))
    save_csv(output / "tableI.csv", scalars)
    delta = obs["diff_sse"]
    return dict(mixed_difference=delta[0], mixed_difference_se=se(delta),
                max_deviation_percent=max(abs(x["signed_relative_percent"]) for x in scalars),
                fields=len(matrices)*512)


def torus(data, output, fit):
    model = load(data / "torus/model.npz")
    np.testing.assert_allclose([model["m"],model["mse"]], [fit["M"],fit["M_se"]],
                               rtol=0, atol=2e-12)
    blocks = load(data / "torus/blocks.npz")
    check(all(len(b)==128 and np.isfinite(b).all() for b in blocks.values()), "Torus blocks")
    ratios, gaps = energies(blocks)
    minus = energies(blocks, -fit["M_se"])[0]
    plus = energies(blocks, fit["M_se"])[0]
    lattice = read_csv(data / "benchmarks/lattice.csv")
    denom = float(lattice[0]["Eb_over_v"])
    rows = []
    for row in lattice:
        key = str(10*int(row["nx"]) + int(row["ny"])) + str(int(row["parity"]=="odd"))
        idx = int(row["rank"]) - int(key!="00")
        x = ratios[key][:,idx]
        y = gaps[key][:,idx]
        ref = float(row["Eb_over_v"])/denom
        lower, upper = minus[key][0,idx], plus[key][0,idx]
        rows.append(dict(row, G17=x[0], se=se(x), lattice=ref, relative=100*(x[0]/ref-1),
                         gap=y[0], gap_se=se(y), sphere_effect=(upper-lower)/2,
                         at_minus_Mse=lower, at_plus_Mse=upper, R=2., m=float(model["m"]),
                         K=17, N=len(blocks["sample"])*512))
    save_csv(output / "torus_comparison.csv", rows)
    np.savez_compressed(output / "torus_jackknife.npz", **ratios)
    square, octagon = read_csv(data / "benchmarks/lattice_Fig2.csv")
    return dict(even=rows[3], second_odd=rows[1], largest=max(rows,key=lambda x:abs(x["relative"])),
                fields=rows[0]["N"], sectors=len({(r["nx"],r["ny"]) for r in rows}),
                lattice_spread_percent=[100*(float(octagon[k])/float(square[k])-1)
                                        for k in ("even1_over_odd1","odd2_over_odd1")])


def fit_two_terms(stats):
    """Q3 and leg in the original fit. Solve the two energy stationarity
    equations after eight steps minimizing the linearized residual.
    """
    scales = stats["F"].std(0)
    x = stats["F"]/scales
    d = stats["D"]/scales
    h = stats["H"]/scales/scales[:,None]

    def fields(z):
        weights = softmax(stats["ll"]-2*(x@z))
        hz = h@z
        energy = stats["V"] + (d-.5*hz)@z
        return weights, energy, d-hz

    lower = np.array([-np.inf,0.])
    z = np.zeros(2)
    for _ in range(8):
        w,e,j = fields(z)
        j -= w@j
        e -= w@e
        z = solve((j.T*w)@j + 1e-10*np.eye(2), j.T@(w*(j@z-e)), assume_a="pos")
        z = np.maximum(z,lower)

    def gradient(z, jac=False):
        w,e,j = fields(z)
        c = x-w@x
        e -= w@e
        if jac:
            return -2*(c.T*w)@(j-2*c*e[:,None])
        return -2*c.T@(w*e)
    fit = least_squares(gradient, z, jac=lambda a: gradient(a, True), bounds=(lower,np.inf),
                        gtol=1e-11, ftol=1e-12, xtol=1e-12)
    check(fit.success and np.linalg.norm(fit.fun)<1e-6, "Two-parameter stationarity")
    return fit.x/scales


def two_terms(data, output, labels):
    folder = data / "two"
    coeff = fit_two_terms(load(folder / "fit.npz"))
    blocks = load(folder / "blocks.npz")
    check(blocks["mat"].shape==(384,15,2,8,8), "Two-parameter sphere blocks")
    dims = sphere_spectrum(blocks["mat"], fixed=True)
    counts = [int(np.sum(dims[0,p::2]<6)) - int(p==0) for p in (0,1)]
    check(counts == [19,19], "Unexpected S5 parity counts")
    save_csv(output / "figureS1.csv", assigned_levels(labels, dims, True))
    return dict(a=coeff[0], b=coeff[1], even=counts[0], odd=counts[1], fields=len(blocks["mat"])*512)
