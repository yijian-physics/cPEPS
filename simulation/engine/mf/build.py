"""Rebuild the sampling backend. Requires g++ on Linux or Zig C++ on Windows."""
from pathlib import Path
import os,subprocess,shutil
def build():
    root=Path(__file__).resolve().parent
    src=root/'sphere/archive/work/spectroscopy'
    cpp='\n'.join((src/(name+'.cpp')).read_text(encoding='utf8').replace('#include "layers.cpp"','')
                   for name in ['layers','amplitude','fused','power','bulk/physical'])
    if os.name=='nt':
        cpp=cpp.replace('extern "C" ','extern "C" __declspec(dllexport) ').replace("M_PI","3.14159265358979323846")
        cc=[os.environ.get('ZIG','zig'),'c++']
    else:
        cc=[os.environ.get('CXX','g++'),'-fPIC']
    (src/'combined.cpp').write_text(cpp,encoding='utf8')
    subprocess.run(cc+['-shared','-std=c++17','-O3','-march=native','-ffast-math','-DNDEBUG','-o','combined.so','combined.cpp'],cwd=src,check=True)
    for name in ['layers.so','_amplitude.so','_fused.so','_power.so','bulk/physical.so']:
        shutil.copyfile(src/'combined.so',src/name)
if __name__=='__main__': build()
