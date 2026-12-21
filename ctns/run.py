"""Replay from archived measurements. No manuscript results enter the estimators."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import shutil
import subprocess
import sys

from .core import read_csv, save_json
from . import fidelity, finite, gaussian, parameters, spectra

ROOT = Path(__file__).resolve().parents[1]


def draw(output, measurements, latex=False):
    folder = output / "figures"
    folder.mkdir()
    # Keep the original plotting scripts isolated from both the archive and
    # each other. Every numeric input here was just generated in this run.
    with TemporaryDirectory() as td:
        p = Path(td)
        (p/"figures").mkdir()
        (p/"data").mkdir()
        for name in ["figure1.csv","tower.csv","sphere_K17.csv","torus_comparison.csv",
                     "fidelity.json","fidelity_torus.json"]:
            shutil.copyfile(output/name,p/"data"/name)
        shutil.copyfile(measurements/"benchmarks/lattice.csv",p/"data/lattice.csv")
        for fig in ("figure1","figure2","figureS1","figureS2"):
            script = fig+".py"
            if fig == "figure1" and latex:
                script = "figure1_tex.py"
                shutil.copyfile(ROOT/"figures/plot_style.py",p/"plot_style.py")
            shutil.copyfile(ROOT/"figures"/script,p/script)
            if fig.startswith("figureS"):
                shutil.copyfile(output/(fig+".csv"),p/(fig+".csv"))
            subprocess.run([sys.executable, script], cwd=p, check=True, stdout=subprocess.DEVNULL)
            name = fig + ".pdf"
            src = p if fig.startswith("figureS") else p/"figures"
            shutil.copyfile(src/name,folder/name)


def compute(data, output, quick=False):
    refs = json.loads((data/"benchmarks/scalars.json").read_text())
    labels = read_csv(data/"benchmarks/multiplets.csv")
    print("Fitting five sphere masses and evaluating the physical-field spectra",flush=True)
    fit = spectra.fit_masses(data,output)
    result = {"mass":fit, "gaussian":gaussian.run(data,output,fit["M"]),
              "sphere":spectra.sphere(data,output,refs,labels),
              "torus":spectra.torus(data,output,fit)}
    print("Evaluating both statistical fidelity bounds and the S5 variational fit",flush=True)
    for tag,folder,name in [("s300","sphere","fidelity.json"),("t200","torus","fidelity_torus.json")]:
        f = fidelity.estimate(data/folder,tag)
        save_json(output/name,f)
        result[folder]["fidelity"] = f
    result["two"] = spectra.two_terms(data,output,labels)
    result["finite"] = finite.run(data/"auxiliary",output,refs,quick=quick)
    result["finite"]["parameters"] = parameters.auxiliary(data)
    save_json(output/"summary.json",result)
    return result
