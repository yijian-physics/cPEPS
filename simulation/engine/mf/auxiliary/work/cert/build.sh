#!/bin/bash
set -eu
cd "$(dirname "$0")"
g++ -std=c++17 -fPIC -shared -march=native -mprefer-vector-width=512 -O3 -ffast-math layers.cpp -o layers.tmp.so
mv layers.tmp.so layers.so
bash bulk/build.sh
g++ -std=c++17 -fPIC -shared -march=native -mprefer-vector-width=512 -O3 -ffast-math tail.cpp -o tail.tmp.so
mv tail.tmp.so _tail.so
g++ -std=c++17 -fPIC -shared -march=native -O3 -ffast-math mix.cpp -o mix.tmp.so && mv mix.tmp.so mix.so
g++ -std=c++17 -fPIC -shared -march=native -mprefer-vector-width=512 -O3 -ffast-math amplitude.cpp -o amplitude.tmp.so && mv amplitude.tmp.so _amplitude.so
