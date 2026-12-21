#!/bin/bash
set -eu
cd "$(dirname "$0")"
bash bulk/build.sh
for pair in 'layers layers' 'amplitude _amplitude' 'fused _fused' 'power _power' ; do
 read -r a b <<< "$pair"
 if [ -e "$a.cpp" ];then
 g++ -std=c++17 -fPIC -shared -march=native -mprefer-vector-width=512 -O3 -ffast-math "$a.cpp" -o "$b.tmp.so"
 mv "$b.tmp.so" "$b.so"
 fi
done
