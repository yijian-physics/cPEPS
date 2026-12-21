"""Finite-width auxiliary-field analysis (S6)."""
import json
import numpy as np
from . import auxiliary_ritz as ritz
from .core import check, influence, linear_fit, load, se, save_csv

LABELS = [
    "E0 Eeps Eeps2 Esig Esig2 ssE sEs EEE split overlap rawA rawB rawC oddnorm evennorm",
    "Edsig Edsig3 Edeps Edeps3",
    "ET Eeps22 Eeven22 Esig22 Eodd22",
]
CHANNELS = [("00", "01"), ("11", "10"), ("20", "21")]


def calibration(folder):
    """Propagate each independent mass root into the prediction at R = 3.

    The R = 3 deletion order agrees with the spectral solves, so its
    contributions must be added before taking a norm.
    """
    roots = load(folder / "mass_roots.npz")
    ids = list(range(200, 351, 25))
    radii = np.array(ids) / 100
    arrays = [roots[f"r{i}"] for i in ids]
    values = np.array([x[0] for x in arrays])
    errors = np.array([np.linalg.norm(influence(x)) for x in arrays])
    beta, cov, transform, chi2 = linear_fit(radii, values, errors)
    contributions = np.vstack([np.outer(influence(x), col)
                               for x, col in zip(arrays, transform.T)])
    np.testing.assert_allclose(contributions.T @ contributions, cov, rtol=1e-9)
    pred = np.array([1., 1./9])
    direct = slice(sum(len(x)-1 for x in arrays[:ids.index(300)]), None)
    direct = slice(direct.start, direct.start + len(roots["r300"]) - 1)
    result = dict(radii=radii, roots=values, errors=errors, intercept=beta[0],
                  curvature=beta[1], covariance=cov, chi2=chi2, mass=pred @ beta,
                  mass_se=np.sqrt(pred @ cov @ pred))
    return result, contributions @ pred, direct


def low_spins(folder, j, mass):
    """Rebuild the K=23 sector matrices, then perform four-fold estimation."""
    meta = json.loads((folder / f"spin{j}.json").read_text())
    step = mass - meta["target"]
    blocks = [load(folder / f"spin{j}_{i}{c}.npz")["U"]
              for i in range(4) for c in "AB"]
    u = np.concatenate(blocks)
    check(len(u) == 128 and meta["g"] == 58, "S6 ensemble mismatch")
    products = load(folder / f"spin{j}_products.npz")["P"]
    basis = {k: ritz.basis(meta, k, 22 if k == "21" else 23,
                           8 if k == "10" else 10) for k in CHANNELS[j]}
    matrices = {k: ritz.matrix(meta, u, products, j, b) for k, b in basis.items()}
    z = ritz.matrix(meta, u, products, j, *basis.values()) if j == 0 else None
    result = dict(full=ritz.evals(matrices, z, 4, np.full(129, step)),
                  up=ritz.evals(matrices, z, 4, [step+.001]),
                  down=ritz.evals(matrices, z, 4, [step-.001]))
    # Each cohort contributes 16 consecutive blocks to *each* of the four folds.
    for i, cohort in enumerate("AB"):
        ids = np.arange(128).reshape(4, 2, 16)[:, i].ravel()
        sub = {key: a[ids] for key, a in matrices.items()}
        result[cohort] = ritz.evals(sub, None if z is None else z[ids], 4, np.full(65, step))
    return result


def spin_three(folder, mass):
    """The separate 32-block spin-three sample has its own stress normalization."""
    meta = json.loads((folder / "m300_19.json").read_text())
    np.testing.assert_allclose(meta["target"], mass, rtol=0, atol=2e-13)
    items = [load(folder / f"E300_19_{n}.npz") for n in (91, 92, 93, 95)]
    products = items[0]["P"]
    for f in items:
        np.testing.assert_allclose(f["P"], products, rtol=1e-12, atol=1e-12)
    u = np.concatenate([x["U"] for x in items])
    count = np.array(meta["mask"])
    y = np.zeros((32, 3, len(count), 11))
    mask = np.arange(11) < count[:, None]
    indices = (np.cumsum(count)[:, None] - count[:, None] + np.arange(11))[mask]
    y[:, :, mask] = u[:, :, indices]
    spectra = {}
    for key, names in {"00":["vac","eps","e20"], "20":["T","e22"],
                       "30":["dT","e33"], "31":["s33"]}.items():
        a = ritz.sector(meta, y, products, key, 19, 10)
        v, _, _ = ritz.solve(a, len(names), 2)
        spectra.update(zip(names, v))
    return {k: 3*(spectra[k]-spectra["vac"])/(spectra["T"]-spectra["vac"])
            for k in ("s33", "e33", "dT")}


def combine(by_spin, tag):
    x = {k: col for j, record in enumerate(by_spin)
         for k, col in zip(LABELS[j].split(), record[tag].T, strict=True)}
    unit = (x["ET"] - x["E0"]) / 3
    dim = {k[1:]: (v-x["E0"])/unit for k, v in x.items()
           if k.startswith("E") and k not in ("E0", "ET", "EEE")}
    dim.update({k:x[k] for k in ("ssE", "sEs", "EEE")})
    return dim


def run(folder, output, refs, quick=False):
    fit, mass_effect, shared = calibration(folder)
    series = []
    for j in range(3):
        saved = load(folder / f"spin{j}.npz")
        np.testing.assert_allclose(saved["full_m"], fit["mass"], rtol=0, atol=2e-13)
        check(saved["labels"].tolist() == LABELS[j].split(), "Unexpected S6 columns")
        if not quick:
            print(f"  S6, spin {j}, solving four folds with 128 block deletions", flush=True)
            matrices = low_spins(folder, j, fit["mass"])
            for tag, a in matrices.items():
                np.testing.assert_allclose(a, saved[tag], rtol=3e-7, atol=2e-8,
                                           err_msg=f"S6 J={j} {tag}")
            series.append(matrices)
        else:
            series.append(saved)
    central, up, down, a, b = [combine(series, tag) for tag in ("full","up","down","A","B")]
    result, cohorts = {}, {}
    for name, x in central.items():
        derivative = (up[name][0] - down[name][0]) / .002
        contribution = mass_effect * derivative
        contribution[shared] += influence(x)
        result[name] = (x[0], np.linalg.norm(contribution))
        if name in ("sig", "eps"):
            cohorts[name] = dict(A=a[name][0], A_se=se(a[name]), B=b[name][0], B_se=se(b[name]),
                                 combined_z=abs(a[name][0]-b[name][0])/np.hypot(se(a[name]), se(b[name])))
    for name, x in spin_three(folder, fit["mass"]).items():
        result[name] = x[0], se(x)
    result["T"] = (3., 0.)
    levels = []
    for family, names, primary in [
        ("sigma", "sig dsig sig2 sig22 dsig3 s33", refs["sigma"]),
        ("epsilon", "eps deps eps2 eps22 deps3 e33", refs["epsilon"]),
        ("T", "T dT", 3.)
    ]:
        jlist = [2, 3] if family == "T" else [0, 1, 0, 2, 1, 3]
        for name, j, rank in zip(names.split(), jlist, (0,1,2,2,3,3)):
            v, err = result[name]
            levels.append(dict(family=family, spin=j, rank=rank, name=name, value=v, se=err,
                               ref=primary+rank, K=19 if j==3 else (22 if name=="sig22" else 23),
                               D=8 if name in ("deps", "deps3") else 10))
    save_csv(output / "figureS2.csv", levels)
    table = []
    for name, key, field in zip(
            ["Delta_sigma","Delta_epsilon","lambda_sigma_sigma_epsilon",
             "lambda_sigma_epsilon_sigma","lambda_epsilon_epsilon_epsilon"],
            ["sigma","epsilon","phi_sse","V_sse","V_eee"], ["sig","eps","ssE","sEs","EEE"]):
        v, err = result[field]
        ref = round(refs[key], 6)
        table.append(dict(observable=name, R=3, mass=fit["mass"], K_aux=23, estimate=v,
                          jackknife_se_including_mass=err, bootstrap=ref,
                          signed_difference_percent=100*(v/ref-1)))
    save_csv(output / "tableSV.csv", table)
    return dict(fit=fit, independent_halves=cohorts)
