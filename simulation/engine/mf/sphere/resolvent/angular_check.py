"""Count copies of spin J in symmetric products up to a common angular grade."""
import numpy as np, json
from collections import defaultdict, Counter
from pathlib import Path
from itertools import combinations_with_replacement
base=Path(__file__).resolve().parent.parent/'archive/work'
files=[base/'spectroscopy/inputs/angular25.npz',base/'ctns_R3_local/kern/inputs/high.npz']
def expected(grade=23):
    a={((),0):1}
    for l in range(1,10):
        for m in range(-l,l+1):
            for (modes,z),v in list(a.items()):
                cost=2*sum(modes)+len(modes)
                for n in range(1,(grade-cost)//(2*l+1)+1):
                    key=(modes+(l,)*n,z+n*m)
                    a[key]=a.get(key,0)+v
    reps={}
    for J in range(7):
        pred={}
        for (M,z),v in a.items():
            if z==J and (sum(M)-J)%2==0:
                h=v-a.get((M,z+1),0)
                if h:pred[M]=h
        reps[J]=Counter(pred)
    return reps
