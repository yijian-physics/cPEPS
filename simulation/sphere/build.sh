#!/bin/bash
set -eu
cd "$(dirname "$0")"
python3 build.py
bash compile.sh
bash compilesingle.sh
(cd torus && bash build.sh)
g++ -std=c++17 -shared -O3 -march=native -ffast-math -fopenmp-simd -fPIC tcalc.cpp -o tcalc.so
bash auxiliary/work/cert/build.sh
