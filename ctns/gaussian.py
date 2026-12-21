"""Free vacuum, UV energy density (Fig. 1) and Wick shifts (S1, Table SIII)."""
from collections import Counter
import numpy as np
from scipy.integrate import quad
from scipy.special import k1
from .core import check, load, save_csv

LAMBDA, MU, G = 4., .5, 58.
MATCHED = LAMBDA * (LAMBDA**2 - MU**2) / 2


def variance(k, regulated):
    return np.sqrt((LAMBDA**2 + (k*k if regulated else 0)) / (k*k + MU**2))


def energy(k, w):
    """Per d ln(k), divided by Lambda^3. Rationalize the UV subtraction."""
    q = k*k
    p = w/(LAMBDA-MU)
    exact = LAMBDA*np.sqrt((q+MU**2)/(q+LAMBDA**2))
    trial = LAMBDA - w/(q+p)
    shift = LAMBDA**2*(LAMBDA**2-MU**2)/((q+LAMBDA**2)*(LAMBDA+exact))
    delta = (1+q/LAMBDA**2)*(shift-w/(q+p))**2/(4*trial)
    return q*delta/(2*np.pi*LAMBDA**3)


def sphere_shift(radius=3.):
    # Include the leading analytic tail of the degeneracy-weighted sum.
    n = 100000
    ell = np.arange(n, dtype=float)
    q = ell*(ell+1)/radius**2
    x = .5 / np.sqrt(q+MU**2) / (1+q/LAMBDA**2)**1.5
    value = ((2*ell+1)@x + LAMBDA**3*radius**4/(2*n*n))/(4*np.pi*radius**2)
    plane = LAMBDA**2/(4*np.pi*(LAMBDA+MU))
    return G*(value-plane)/2


def torus_shift(radius=2.):
    """Poisson sum without the planar image. Combine the two denominators
    with a Feynman parameter cos²(t) before the radial Fourier transform.
    """
    side = 2*np.sqrt(np.pi)*radius
    shells = Counter(i*i+j*j for i in range(-8,9) for j in range(-8,9) if i or j)
    ans = 0.
    for n, mult in shells.items():
        d = np.sqrt(n)*side
        def integrand(t):
            s = np.sin(t)**2
            m = np.sqrt(MU**2+(LAMBDA**2-MU**2)*s)
            return s*k1(d*m)/m
        integral = quad(integrand, 0, np.pi/2, epsabs=1e-18)[0]
        ans += mult*d*LAMBDA**3/(2*np.pi**2)*integral
    return G*ans/2


def run(data, output, mass):
    ka = np.geomspace(.075,13.5,600)*LAMBDA
    kb = np.geomspace(.7,140.,600)*LAMBDA
    curves = dict(k_a=ka/LAMBDA, regulated=variance(ka,True),
                  unregulated=variance(ka,False), k_b=kb/LAMBDA,
                  matched=energy(kb,MATCHED), half=energy(kb,MATCHED/2))
    save_csv(output/"figure1.csv", [dict(zip(curves,row)) for row in zip(*curves.values())])
    check(np.min(curves["regulated"])>=1 and np.min(curves["unregulated"])<1,
          "Variance floor")
    x = np.cos((2*np.arange(1,4)-1)*np.pi/7)
    poles = MU**2+(LAMBDA**2-MU**2)*(1+x)/2
    weights = 2*LAMBDA*(poles-MU**2)/7
    for k in range(6):
        def moment(t):
            p = MU**2 + (LAMBDA**2-MU**2)*np.sin(t)**2
            return 2*LAMBDA/np.pi*(p-MU**2)*p**k
        np.testing.assert_allclose(weights@poles**k,quad(moment,0,np.pi/2)[0],rtol=1e-13)
    result = {}
    for folder, m, shift, grade, correction in [
            ("sphere", .235, sphere_shift(), 13, 20),
            ("torus", mass, torus_shift(), 17, 18)]:
        fit = load(data/folder/"new.npz")
        l = int(fit["L"])
        modes = (l+1)**2 if folder=="sphere" else (2*l+1)**2
        if folder=="sphere":
            model = load(data/folder/"mass.npz")
            np.testing.assert_allclose(shift,model["r"]-model["mass"],rtol=0,atol=1e-8)
        else:
            np.testing.assert_allclose(m+shift,fit["r"],rtol=0,atol=2e-12)
        check(fit["parent"].size==12 and fit["b"].size==13,"Vacuum dimensions")
        result[folder] = dict(mass=m, r=m+shift, cutoff=l, modes=modes, nodes=[36,correction],
                              grade=grade, training=int(fit["n"])*128, amplitudes=fit["b"],
                              parent=fit["parent"])
    return dict(settings=result, poles=poles, weights=weights)
