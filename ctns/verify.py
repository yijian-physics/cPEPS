"""Regression checks. Only this module reads the reference results."""
from hashlib import sha256
import json
from pathlib import Path
import re
import numpy as np

from .core import check, read_csv
from .tables import pm


def integrity(root):
    paths = (root/"SHA256SUMS").read_text().splitlines()
    for line in paths:
        digest, name = line.split("  ", 1)
        check(sha256((root/name).read_bytes()).hexdigest() == digest,
              f"Changed or corrupt input {name}")
    return len(paths)


def compare(actual, reference, label):
    if isinstance(reference, dict):
        check(actual.keys() == reference.keys(), f"Different keys in {label}")
        for k in reference:
            compare(actual[k], reference[k], f"{label}.{k}")
        return
    if isinstance(reference, str):
        try:
            reference = float(reference)
            actual = float(actual)
        except ValueError:
            check(actual == reference, f"{label}, got {actual}, expected {reference}")
            return
    np.testing.assert_allclose(actual, reference, rtol=1e-7, atol=3e-10,
                               equal_nan=False, err_msg=label)


def unrounded(out, expected):
    for src in sorted(expected.glob("*.json")):
        compare(json.loads((out/src.name).read_bytes()), json.loads(src.read_bytes()), src.name)
    for src in sorted(expected.glob("*.csv")):
        got, ref = read_csv(out/src.name), read_csv(src)
        for i, (a, b) in enumerate(zip(got, ref, strict=True)):
            if src.name == "sphere_K17.csv":
                b.pop("source")
                b["cutoff"] = str([24, 30, 72, 42, 72][i])
            compare(a, b, f"{src.name} row {i+1}")


def tex_rows(tex):
    pattern = r"\\begin\{ruledtabular\}\s*\\begin\{tabular\}\{[^\n]+\}\n(.*?)\\end\{tabular\}"
    blocks = re.findall(pattern, tex, re.S)
    check(len(blocks) == 6, "Expected six tables in the manuscript")
    for block in blocks:
        rows = [s.strip().removesuffix(r"\hline").strip()[:-2].strip()
                for s in block.splitlines() if "&" in s and s.strip().endswith((r"\\", r"\hline"))]
        yield rows[1:]  # skip column headings


def printed(out, summary, rows, expected, paper=None):
    tex = Path(paper).read_text(encoding="utf8") if paper else None
    manuscript = dict(zip(rows, tex_rows(tex), strict=True)) if tex else {}
    for name, body in rows.items():
        target = (expected/f"table{name}.txt").read_text().splitlines()
        for i, (a, b) in enumerate(zip(body, target, strict=True)):
            check(a == b, f"Table {name} row {i+1}\n{a}\nexpected {b}")
        if tex:
            check(body == manuscript[name], f"Table {name} has changed in the supplied TeX")
    m = summary["mass"]
    t = summary["torus"]
    s = summary["sphere"]
    f = summary["finite"]
    z = f["independent_halves"]
    a = summary["two"]
    check((a["even"], a["odd"], a["fields"]) == (19, 19, 196608), "S5 sample")
    check((len(read_csv(out/"figureS2.csv")), t["sectors"]) == (14, 6), "Sector count")
    check((t["largest"]["nx"], t["largest"]["ny"]) == ("2", "2"), "Largest discrepancy")
    values = [pm(r["mass"], r["mass_se"], 5) for r in read_csv(out/"sphere_K17.csv")]
    values += [pm(m["M"], m["M_se"], 5), pm(m["c"], m["c_se"], 4),
               pm(s["mixed_difference"], s["mixed_difference_se"], 4),
               f'{a["a"]:.8f}', f'{a["b"]:.8f}', f'{f["fit"]["mass"]:.6f}',
               f'{z["sig"]["combined_z"]:.1f}', f'{z["eps"]["combined_z"]:.1f}']
    target = ["0.25471(48)", "0.24129(49)", "0.23405(60)", "0.22904(63)", "0.22683(53)",
              "0.21727(54)", "0.1499(34)", "0.0106(50)", "-0.13753265", "0.83118785",
              "0.232018", "3.1", "3.7"]
    action = f["parameters"]
    values += [f'{action["pilot_mass"]:.6f}'] + [f"{x:.6f}" for x in action["s"]]
    target += ["0.221565", "4.788869", "13.184511"]
    deviations = [abs(float(v["signed_relative_percent"])) for v in read_csv(out/"tableI.csv")]
    values += [rf"{x:.2f}\%" for x in (min(deviations), max(deviations))]
    values += [rf"{x:.1f}\%" for x in t["lattice_spread_percent"]]
    target += [r"0.25\%",r"0.75\%",r"2.4\%",r"2.0\%"]
    for geo, goal in [("sphere", ["99.9158", "99.8028", "36", "85"]),
                      ("torus", ["99.9895", "99.9806", "27", "26"])]:
        est = summary[geo]["fidelity"]
        values += [rf"{100*est[key]['F']:.4f}\%" for key in ("joint", "margin200")]
        values += [rf"{100*est['peak'][key]:.0f}\%" for key in ("V","C")]
        target += [num + r"\%" for num in goal]
    nlimits = sum(len(summary[k]["fidelity"]["stats"]) for k in ("sphere", "torus"))
    values.append(rf"{100*nlimits*.0025:.2f}\%")
    target.append(r"4.25\%")
    for value, ref in zip(values, target, strict=True):
        check(value == ref, f"Text value {value} differs from {ref}")
        if tex:
            check(value in tex, f"{value} missing in the supplied TeX")
    return {"table_rows": {name:len(r) for name,r in rows.items()}, "other_values": len(values),
            "manuscript_sha256": sha256(Path(paper).read_bytes()).hexdigest() if paper else None}
