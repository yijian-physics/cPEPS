#!/bin/bash
set -eu
exec 9>"./ctns67_$1$2.lck"
flock 9
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$0")"
case "$1" in
 s) cd auxiliary/work/cert; python3 bridge.py 21 4 "$3" "$2" 192541538 run67trace .96 ;;
 c) cd auxiliary/work/cert; python3 trace_mix.py 300 33 240 3.30 40 "$3" "$2" run67corr 2 .92 297563853 ;;
 t) cd torus; python3 trace.py 200 "$((1000+$2))" "$3" 160 264 40 run67loop ;;
esac
