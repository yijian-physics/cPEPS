import functools
import numpy as np
from itertools import product
sectors=[(0,0),(1,0),(1,1),(2,0),(2,1),(2,2)]
def modes(g):
 # Multisets of momenta at fixed total translation character.
 tab=[(1+abs(i)+abs(j),i,j) for i in range(-9,10) for j in range(-9,10) if 1+abs(i)+abs(j)<=g]
 tab.sort()
 @functools.lru_cache(None)
 def gen(i,x,y,rem):
    if abs(x)+abs(y)>rem:return ()
    out=[()] if x==y==0 else []
    for j in range(i,len(tab)):
        c,m,n=tab[j]
        if c>rem:break
        if x==m and y==n:out.append(((m,n),))
        if 2*c>rem or abs(x-m)+abs(y-n)>=rem-c:continue
        for t in gen(j,x-m,y-n,rem-c):
            if t:out.append(((m,n),)+t)
    return tuple(out)
 res={p:gen(0,*p,g) for p in sectors}
 return res
if __name__=='__main__':
 for g in [10,11,12,13,14]:
    d=modes(g)
    print(g,[(x,[sum(len(t)%2==j for t in a) for j in [0,1]])for x,a in d.items()])
