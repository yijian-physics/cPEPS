set -e
sed -e 's/\[128\]/[256]/g' sphere/archive/work/spectroscopy/layers.cpp > wide.cpp
g++ -shared -fPIC -march=native -O3 -ffast-math -mprefer-vector-width=512 -o multi.so multi.cpp
cd sphere/archive/work/cert
g++ -shared -fPIC -O3 -march=native -ffast-math -mprefer-vector-width=512 tail.cpp -o _tail.so
