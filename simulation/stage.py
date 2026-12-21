#!/usr/bin/env python3
"""Assemble a single native campaign outside the checked-in sources."""
import argparse
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
BUILD = {
    "sphere": "bash build.sh",
    "mass": """g++ -std=c++17 -march=native -mprefer-vector-width=512 -O3 -ffast-math -shared -fPIC src/poly.cpp -o src/poly.so
(cd mf && bash build.sh)""",
    "r4": "bash build.sh",
    "torus": "(cd T20 && bash build.sh)",
    "two": "bash archive/work/spectroscopy/build.sh",
    "auxiliary": "bash fastmc/build.sh",
}
RUN = {
    "sphere": """python3 calculate.py s300 96 "$JOBS"
python3 evaluate67.py s300 v 0 192 "$JOBS"
python3 spectrum67.py s300 192 "$JOBS"
python3 evaluate67.py s300 p 0 128 1
for rep in 0 1 2 3; do
    bash loops.sh s "$rep" 160
    bash loops.sh c "$rep" 48
done
python3 collect.py""",
    "mass": """cd mf
for tag in s200 s250 s300 s350; do
    python3 ../src/calibrate.py "$tag"
done""",
    "r4": """source env.sh
date +%s > logs/start
python3 vacuum.py
python3 backend.py
bash run_next.sh 131072
python3 pack_mass.py""",
    "torus": "bash run.sh",
    "two": """cd resolvent
export PYTHONPATH="$PWD"
python3 simple/draw.py 0 64
python3 simple/features.py "$JOBS" 0 64
python3 train_pair.py
if [ "$mode" = fit ]; then exit 0; fi
python3 compare/draw_states.py new "$JOBS" -128 1536
python3 compare/measure_towers.py fit 128 "$JOBS"
python3 compare/extend_study.py extended "$JOBS" 0 160
python3 compare/extend_study.py extended "$JOBS" 160 384
python3 pack_two.py""",
    "auxiliary": """export PYTHONPATH="$PWD/base/rescan:$PWD/fastmc"
export REPLAY_DIR="$PWD/draws" REPLAY_OUTPUT="$PWD/logs" FASTMC_COMPACT=1
export CTNS_CACHE="$PWD/cache" MATCH_TMP="$PWD/cache" TOWER_RAW="$PWD/cache"
python3 fastmc/run.py 300 30 1536
python3 fit_action.py
if [ "$mode" = fit ]; then exit 0; fi
for j in 63 64 65 66 81 82 83 84; do
    python3 fastmc/run.py 300 "$j" 4096
done""",
}
HEADER = """#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export JOBS="${JOBS:-3}"
mode="${1:-run}"
"""


def stage(name, dest):
    dest = dest.resolve()
    if dest.is_relative_to(ROOT) or (dest.exists() and any(dest.iterdir())):
        raise SystemExit("Choose a fresh directory outside simulation/")
    dest.mkdir(parents=True, exist_ok=True)
    if name == "sphere":
        shutil.copytree(ROOT/"engine/mf", dest, dirs_exist_ok=True)
    if name in ("mass", "r4", "torus"):
        base = dest/"T20" if name == "torus" else dest
        shutil.copytree(ROOT/"engine", base, dirs_exist_ok=True)
        (base/"mf/auxiliary").rename(base/"mf/aux")
    shutil.copytree(ROOT/name, dest, dirs_exist_ok=True)
    if name == "auxiliary":
        shutil.copyfile(ROOT.parent/"data/auxiliary/action.json", dest/"gaussian/g58_300.json")
    for sub in {"torus": ["T20/"+x for x in ("logs","samples","maps","fields","results","mf/torus/out")],
                "mass": ["samples"], "sphere": ["output"],
                "r4": ["maps","training","samples","results","logs"],
                "two": ["resolvent/"+x for x in ("compare/cache","compare/data","simple/cache","cache")],
                "auxiliary": ["cache","draws","logs"]}[name]:
        (dest/sub).mkdir(parents=True, exist_ok=True)
    script = HEADER + 'if [ ! -e .built ]; then\n' + BUILD[name] + '\ntouch .built\nfi\n'
    script += 'if [ "$mode" = build ]; then exit 0; fi\n' + RUN[name] + "\n"
    (dest/"campaign.sh").write_text(script)
    print(f"Prepared {name} in {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=BUILD)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    stage(args.name, args.directory)
