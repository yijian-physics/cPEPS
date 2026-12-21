"""Expose the S5 Gaussian and S6 auxiliary model parameters in public notation."""
from math import comb
import json
import numpy as np
from .core import read_csv, check


def auxiliary(data):
    a = json.loads((data/"auxiliary/action.json").read_bytes())
    m = a["st"]["model"]
    target = np.asarray(a["base"]["theta"])
    beta = np.exp(target[13])
    poles = np.exp(target[11:13])
    np.testing.assert_allclose(poles, m["optimized_auxiliary_poles"], rtol=1e-14)
    np.testing.assert_allclose(beta, 4.)
    check(a["refit"]["ntrain"] == 6144 and a["refit"]["g"] == 58, "Auxiliary fit")
    terms = read_csv(data/"two/gaussian.csv")
    p, w = (np.array([float(t[k]) for t in terms]) for k in ["p_a","w_a"])
    np.testing.assert_allclose(p, m["transformed_poles"], rtol=1e-14)
    check(len(w) == 8 and np.all(w > 0), "S5 Gaussian terms")
    # In the code the quartic is the Wick-ordered square of a quadratic.
    # Expand it into the ordinary monomials used in S6. A constant cancels.
    def polynomial(theta):
        factor = np.zeros((3, 3))
        factor[np.tril_indices(3)] = theta[2:8]
        gram = factor @ factor.T
        return np.array([gram[0,0], 2*np.sqrt(2)*gram[0,2],
                         2*(gram[0,1]+gram[2,2]), 2*np.sqrt(2)*gram[1,2], gram[1,1]])

    np.testing.assert_allclose(polynomial(m["theta"]), m["quartic_polynomial_coefficients"])
    directions = np.asarray(m["directions"])
    vandermonde = np.array([comb(4,j)*directions[:,0]**(4-j)*directions[:,1]**j
                            for j in range(5)])
    k = np.linalg.solve(vandermonde, polynomial(target))
    cov = np.array(m["direction_wick_covariances"])
    quadratic = target[[8, 9, 9, 10]].reshape(2, 2)/beta**2
    quadratic -= (directions.T*(k*cov))@directions/(2*beta**4)
    c2 = np.array([quadratic[1,1]/2, quadratic[0,1], quadratic[0,0]/2])
    c4 = polynomial(target)[::-1]/(24*beta**4)
    # Check the conversion against the sum over normal-ordered directions.
    for x, y in [(1., 0.), (0., 1.), (-2., .5), (1.1, 4.), (.3, -.9)]:
        v = directions @ [x,y]
        original = (x*x*target[8]+2*x*y*target[9]+y*y*target[10])/(2*beta**2)
        original += k @ (v**4-6*cov*v**2)/(24*beta**4)
        expanded = sum(value*x**i*y**(degree-i) for degree, co in [(2,c2),(4,c4)]
                       for i, value in enumerate(co))
        np.testing.assert_allclose(original, expanded, rtol=1e-12, atol=1e-14)
    return dict(gaussian_p=p, gaussian_w=w, s=poles, h=beta*np.sqrt(poles),
                c2=c2, c4=c4, training=a["refit"]["ntrain"], pilot_mass=a["refit"]["target"])
