#!/usr/bin/env python3
"""Evaluate completed native jobs without altering the reference inputs."""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

for variable in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[variable] = "1"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np
from ctns import fidelity, spectra
from ctns.core import check, load, read_csv, save_json
from ctns.ritz import mass_root


def analyze(name, path, out):
    benchmarks = ROOT/"data/benchmarks"
    labels = read_csv(benchmarks/"multiplets.csv")
    refs = json.loads((benchmarks/"scalars.json").read_bytes())
    if name == "auxiliary":
        fresh = load(path/"refit.npz")
        previous = json.loads((ROOT/"data/auxiliary/action.json").read_bytes())
        return dict(coordinates=fresh["t"], theta=fresh["theta"], mass=fresh["mass"],
                    max_change=np.max(abs(fresh["t"]-previous["base"]["t"])))
    if name in ("mass", "r4"):
        radii = (4.,) if name == "r4" else (2., 2.5, 3., 3.5)
        return {str(r):dict(zip(("mass","se","N"),mass_root(path/"samples",r))) for r in radii}
    with TemporaryDirectory() as td:
        data = Path(td)
        (data/"benchmarks").symlink_to(benchmarks, target_is_directory=True)
        if name == "fit":
            (data/"mass").mkdir()
            for i in (200,250,300,350,400):
                job = "r4" if i == 400 else "mass"
                filename = f"s{i}.npz"
                (data/"mass"/filename).symlink_to(path/job/"samples"/filename)
            return spectra.fit_masses(data,out)
        if name == "two":
            folder = data/"two"
            folder.mkdir()
            for target, source in [("fit.npz","simple/fit.npz"),("blocks.npz","compare/data/blocks.npz")]:
                (folder/target).symlink_to(path/"resolvent"/source)
            if not (folder/"blocks.npz").exists():
                a,b = spectra.fit_two_terms(load(folder/"fit.npz"))
                return dict(a=a,b=b,stage="fit only")
            return spectra.two_terms(data,out,labels)
        tag = "s300" if name == "sphere" else "t200"
        folder = path/"output"/tag
        (data/name).symlink_to(folder, target_is_directory=True)
        if name == "sphere":
            result = spectra.sphere(data,out,refs,labels)
        else:
            model = load(folder/"model.npz")
            result = spectra.torus(data,out,dict(M=model["m"],M_se=model["mse"]))
        result["fidelity"] = fidelity.estimate(folder, tag)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["sphere","torus","two","mass","r4","auxiliary","fit"])
    parser.add_argument("path", type=Path, help="the staged campaign directory or parent for fit")
    args = parser.parse_args()
    folder = args.path.resolve()
    check((folder/("mass" if args.name=="fit" else ".")/"campaign.sh").is_file(),
          "Expected a staged campaign directory")
    out = folder/"analysis"
    out.mkdir(exist_ok=True)
    save_json(out/"summary.json", analyze(args.name,folder,out))
    print("Wrote", out/"summary.json")
