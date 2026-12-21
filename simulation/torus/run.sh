#!/bin/bash
# Standalone optional full torus rerun in a clean Linux run directory.
set -eu
cd "$(dirname "$0")"
source T20/env.sh
export WORKERS="${WORKERS:-4}"
export FIT_BLAS="${FIT_BLAS:-4}"
for tag in T20; do
   (
     cd "$tag"
     if [ ! -e ../.built ]; then bash build.sh; fi
     python3 field_run.py
     python3 audit_samples.py
   )
   keys="00 01"
   if [ "$tag" = T20 ];then keys="$keys 100 101 110 111 200 201 210 211 221";fi
   for key in $keys; do
     python3 graded.py "$tag" train "$key"
     python3 graded.py "$tag" project "$key"
   done
   python3 pack.py "$tag" output
done
(
   cd T20
   python3 torus_fidelity.py trace
   python3 torus_fidelity.py resid "$WORKERS"
   python3 torus_fidelity.py mid "$WORKERS"
   python3 torus_fidelity.py collect
   cp results/fidelity.npz ../output/t200/
)
