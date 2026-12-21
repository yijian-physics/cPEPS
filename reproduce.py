#!/usr/bin/env python3
"""Regenerate paper results from the archived Monte Carlo measurements."""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["MPLBACKEND"] = "Agg"

from ctns import run, tables, verify
from ctns.core import check, save_json

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT/"results", help="directory for new files")
    parser.add_argument("--quick", action="store_true", help="use saved S6 spin 0–2 eigenvalues and insertions")
    parser.add_argument("--latex", action="store_true", help="use the manuscript LaTeX font settings for Fig. 1")
    parser.add_argument("--paper", type=Path, help="also compare with the final manuscript TeX")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to keep the scientific consistency checks enabled")
    start = time.monotonic()
    dest = args.out.absolute()
    check(not dest.is_symlink(), "Choose a real output directory")
    dest.mkdir(exist_ok=True, parents=True)
    print("Checking the input archive", flush=True)
    inputs = verify.integrity(ROOT)
    with TemporaryDirectory(dir=dest.parent) as work:
        tmp = Path(work)
        result = run.compute(ROOT/"data", tmp, args.quick)
        rows = tables.write(tmp, result)
        print("Comparing the numerical results and typeset tables", flush=True)
        verify.unrounded(tmp, ROOT/"expected")
        report = verify.printed(tmp, result, rows, ROOT/"expected", args.paper)
        run.draw(tmp, ROOT/"data", latex=args.latex)
        pdfs = list((tmp/"figures").glob("*.pdf"))
        check(len(pdfs) == 4 and all(p.read_bytes().startswith(b"%PDF") for p in pdfs), "Figure output")
        report.update(inputs=inputs, mode="quick" if args.quick else "full", figures=sorted(p.name for p in pdfs))
        files = [p.relative_to(tmp) for p in tmp.rglob("*") if p.is_file()] + [Path("verified.json")]
        report["files"] = sorted(str(x) for x in files)
        old = dest/"verified.json"
        if not old.is_file():
            check(not any((dest/path).exists() for path in files), "Output collision. Use --out with a fresh directory")
        check(not any((dest/p).is_symlink() for p in ("figures","tables")), "Unsafe output directory")
        save_json(tmp/"verified.json", report)
        old.unlink(missing_ok=True)
        for path in files:
            (dest/path).parent.mkdir(parents=True, exist_ok=True)
            (tmp/path).replace(dest/path)
    for geo in ("sphere", "torus"):
        print(f"{geo.capitalize()} fidelity lower estimate {result[geo]['fidelity']['joint']['F']:.4%}")
    print(f"Verified {sum(report['table_rows'].values())} table rows and four figures in "
          f"{time.monotonic()-start:.1f} s. Output in {dest}")


if __name__ == "__main__":
    main()
