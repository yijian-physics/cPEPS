"""Paired held-out comparison of cosine and degree-truncated Ritz warm starts."""
from paired import *
from scipy.special import roots_hermitenorm,logsumexp
class Polys(f.Nested):
    def axes(self,o,order=24):
        x,w=roots_hermitenorm(o);lw=np.log(w/np.sqrt(2*np.pi))
        v,r=roots_hermitenorm(order)
        U=(self.sig*x[:,None]+np.sqrt(self.var)*v)
        P=np.vander(x,7,increasing=True).T.copy()
        z=logsumexp(lw-(self.arr['S']@self.k0)@P[:5],axis=1)
        return U,P,lw,z,r/np.sqrt(2*np.pi)
    def learn(self,t):
        u,P,lw,z,r=self.axes(192)
        W=np.exp(lw-(self.arr['S']@self.params(t)[0])@P[:5]-z[:,None]).sum(0)
        weights=np.outer(W+W[::-1],r);weights/=weights.sum()
        cur=np.ones_like(u);prev=np.zeros_like(u);beta=[0.]
        for j in range(18):
            nex=u*cur-beta[-1]*prev
            beta.append(np.sqrt((nex**2*weights).sum()))
            prev,cur=cur,nex/beta[-1]
        self.beta=np.array(beta)
    def quad(self,o,p):
        if (o,p) in self.quads:return self.quads[o,p]
        u,P,lw,z,r=self.axes(o)
        poly=[np.ones_like(u)];der=[np.zeros_like(u)]
        for j in range(16):
            poly.append((u*poly[j]-self.beta[j]*poly[j-1])/self.beta[j+1])
            der.append((poly[j]+u*der[j]-self.beta[j]*der[j-1])/self.beta[j+1])
        a,d=map(np.array,(poly,der))
        A=a[:2*p:2,None];F=d[:2*p:2,None];At=A.transpose(1,0,2,3);Ft=F.transpose(1,0,2,3)
        M=np.stack([*(A*At*u**k@r for k in range(5)),.5*(F*Ft)@r,-.25*(A*Ft+F*At)@r]).transpose(0,3,1,2).reshape(7,o,p*p)
        co=(a[::2]@r).T;si=(a[1::2]@r).T
        if self.cos_controls:co,si=super().quad(o,p)[3:5]
        self.quads[o,p]=(P,lw,M,co,si,z)
        return self.quads[o,p]
