#!/bin/sh
set -eu
cd "$(dirname "$0")"
g++ -std=c++17 -O3 -march=native -ffast-math -fPIC -shared kernel.cpp -l:libfftw3.so.3 -o kernel.so
