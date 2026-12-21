from bulk import Bulk
from tail import *
class Score:
    # Low cost approximation to grad S, used exclusively as an importance proposal.
    def __init__(self,m,K=None,kind=2):
        K=min(m.L,round(m.R*5) if K is None else K)
        n=(K+1)**2
        a=np.load(root/'out'/f'base{m.id}_1.npz')['b']
        self.n=n;self.q=2*a[m.l[:n]]
        self.t=[]
        for w,t,k in ([(a[-4],.015,K),(a[-3],.09,K),(a[-2],.28,round(3*m.R)),(a[-1],.75,round(2*m.R))] if kind==4 else [(a[-4]+a[-3],.054,K),(a[-1]+a[-2],.407,round(3*m.R))]):
            k=min(K,k);N=(k+1)**2
            F=np.exp(-t*(m.w[:N]-.5))
            c=((F*m.b.F[:N])**2)@(.5/m.a[:N])/m.area
            op=Bulk(m.R,k,0.,24.)
            self.q[:N]+=w*12*(op.wick-c)*(F*m.b.F[:N])**2
            self.t.append((op,N,F,w*F))
    def __call__(self,x):
        v=x[:,:self.n]*self.q
        for op,N,F,W in self.t:
            v[:,:N]+=op(x[:,:N]*F)[1]*W
        return v
