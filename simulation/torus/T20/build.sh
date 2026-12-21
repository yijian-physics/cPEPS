#!/bin/bash
set -eu
source env.sh
g++ -std=c++17 -march=native -mprefer-vector-width=512 -O3 -ffast-math -shared -fPIC src/poly.cpp -o src/poly.so &
p1=$!
cd mf
python3 build.py &
p2=$!
bash compile.sh &
p3=$!
bash compilesingle.sh &
p4=$!
(cd torus && bash build.sh) &
p5=$!
g++ -std=c++17 -shared -O3 -march=native -ffast-math -fopenmp-simd -fPIC tcalc.cpp -o tcalc.so &
p6=$!
bash aux/work/cert/build.sh &
p7=$!
for pid in $p1 $p2 $p3 $p4 $p5 $p6 $p7; do wait $pid; done
