"""Typeset numerical rows from the results at the precision used in the article."""
import math
from .core import read_csv

NAMES = [r"\Delta_\sigma", r"\Delta_\epsilon", r"\lambda_{\sigma\sigma\epsilon}",
         r"\lambda_{\sigma\epsilon\sigma}", r"\lambda_{\epsilon\epsilon\epsilon}"]


def pm(x, error, d):
    return f"{float(x):.{d}f}({round(float(error)*10**d)})"


def row(*values):
    return " & ".join(f"${x}$" for x in values)


def scalars(rows, aux=False):
    err = "jackknife_se_including_mass" if aux else "sampling_se"
    diff = "signed_difference_percent" if aux else "signed_relative_percent"
    for r, name, p in zip(rows, NAMES, [4, 4, 4, 4, 3], strict=True):
        yield row(name, pm(r["estimate"], r[err], p), f'{float(r["bootstrap"]):.6f}',
                  f'{float(r[diff]):+.2f}')


def sphere(rows):
    for r in sorted(rows, key=lambda r: r["parity"] == "even"):
        parent = r["parent"]
        label = {"odd2": r"\sigma_2", "odd3": r"\sigma_3"}.get(parent, parent)
        if parent.startswith(("sigma", "epsilon")):
            label = "\\" + parent
        stress = (parent, r["depth"]) == ("T", "0")
        estimate = "3" if stress else pm(r["dimension"], r["sampling_se"], 4)
        diff = "0.00" if stress else f'{float(r["relative"]):+.2f}'
        yield row(r["J"], label, r["depth"], f'{float(r["CFT"]):.6f}', estimate, diff)


def torus(rows):
    for i, r in enumerate(rows):
        n = f'({r["nx"]},{r["ny"]})'
        sign = "-" if r["parity"] == "odd" else "+"
        entries = ["1", "1", "0.00", "0"]
        if i:
            se = float(r["se"])
            p = 3 if i == 1 else min(4, max(2, 1 - math.floor(math.log10(se))))
            entries = [pm(r["G17"], se, p), f'{float(r["lattice"]):.3f}',
                       f'{float(r["relative"]):+.2f}', f'{float(r["sphere_effect"]):+.4f}']
        yield row(n, sign, r["rank"], *entries)


def count(n):
    return f"{n:,}".replace(",", r"\,") if n >= 10000 else str(n)


def settings(result, geo):
    g = result["gaussian"]["settings"][geo]
    s = result[geo]
    f = s["fidelity"]
    sphere = geo == "sphere"
    tau, t, intervals, half, energy = ((3.30, 1.36, 240, 64, -1.806) if sphere else
                                       (2.64, .80, 160, 40, -.825))
    mass = f'{g["mass"]:.3f}' if sphere else f'{g["mass"]:.8f}'
    yield r"$m_\Sigma$, $r_\Sigma$", rf"{mass},\ {g['r']:.7f}"
    yield r"Cutoff and number $|L|$ of real modes", rf"{g['cutoff']},\ {g['modes']}"
    yield r"Exponential nodes for $U_{\theta,0}$, $\mathcal W[U_{*,0}]$", r",\ ".join(map(str, g["nodes"]))
    yield "Maximum excitation grade $K$", g["grade"]
    yield "Fields for optimization and state selection", count(g["training"])
    yield "Spectral measurement fields", count(s["fields"])
    yield r"Paths for $Z(\tau)$, intervals per path", rf"{count(f['traces'])},\ {intervals}"
    yield r"Additional paths for the omitted modes in $Z(\tau)$", f["corrections"] or None
    yield r"Fields for $e$ and $C(0)$, fields per block", rf"{count(f['fields'])},\ 512"
    yield "Independent midpoints", f["centers"]
    yield "Half paths per midpoint, intervals per half path", rf"{f['arms']},\ {half}"
    yield "$E_*$", f"{energy:.3f}"
    yield r"$\tau$, $t$", f"{tau:.2f}$, $" + f"{t:.2f}"


def limits(result, geo):
    f = result[geo]["fidelity"]
    b = f["joint"]
    yield "$Z_U$", f'{f["ZU"]:.5f}'
    yield "$10^3 e_U$", f'{f["stats"]["dE"][2]*1e3:.4f}'
    yield r"$\gamma$", f'{b["gamma"]:.5f}'
    yield "$a$, $b_0$", rf"{b['a']:.7f},\ {b['b']:.4f}"
    for key, name, scale in [
            ("V", "$10^4 C(0)$", 1e4), ("C", "$10^6 C(t)$", 1e6),
            ("B2", r"$10^8\|B\|_{\widetilde\psi_\theta}^2$", 1e8),
            ("Br2", r"$10^{11}\|BR_L\|_{\widetilde\psi_\theta}^2$", 1e11),
            ("BW2", r"$10^8\|BW\|_{\widetilde\psi_\theta}^2$", 1e8),
            ("grad2", r"$10^8\|D_U B\|_{\widetilde\psi_\theta}^2$", 1e8)]:
        yield name, f'{f["stats"][key][2]*scale:.4f}'
    yield r"$\sqrt{a C(0)+b_0 C(t)}$", f'{b["low"]:.6f}'
    yield r"Upper bound on $\delta_{\rm high}$", f'{b["high"]:.6f}'
    mantissa, exponent = f'{b["pole"]:.2e}'.split("e")
    yield r"Upper bound on $\delta_\theta$", rf"{mantissa}\times10^{{{int(exponent)}}}"


def columns(func, result):
    for (name, s), (_, t) in zip(func(result, "sphere"), func(result, "torus"), strict=True):
        yield name + " & " + row(s) + " & " + ("---" if t is None else row(t))


def write(out, result):
    setup = list(columns(settings, result))
    rows = {"I": list(scalars(read_csv(out/"tableI.csv"))),
            "SI": list(sphere(read_csv(out/"tower.csv"))),
            "SII": list(torus(read_csv(out/"torus_comparison.csv"))),
            "SIII": setup[:6], "SIV": setup[6:] + list(columns(limits, result)),
            "SV": list(scalars(read_csv(out/"tableSV.csv"), True))}
    (out/"tables").mkdir(exist_ok=True)
    for name, lines in rows.items():
        (out/"tables"/f"table{name}.tex").write_text("".join(s + "\\\\\n" for s in lines))
    return rows
