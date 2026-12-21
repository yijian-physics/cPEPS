#!/bin/bash
set -eu
g++ -std=c++17 -shared -march=native -O3 -fopenmp-simd -ffast-math -fPIC fast.cpp -o fast.so.tmp
mv fast.so.tmp fast.so
g++ -std=c++17 -shared -march=native -O3 -fopenmp-simd -ffast-math -fPIC moment.cpp -o moment.so.tmp
mv moment.so.tmp moment.so
g++ -fPIC -shared -std=c++17 -O3 -march=native -ffast-math mix.cpp -o mix.so
