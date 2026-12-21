#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
g++ -O3 -std=c++17 -fPIC -shared -march=native -ffast-math physical.cpp -o "physical.$$.so"
mv "physical.$$.so" physical.so
