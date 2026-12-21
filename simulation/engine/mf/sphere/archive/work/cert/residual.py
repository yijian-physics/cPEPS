from drift import Score
from tail import transfer,hi,np
def pairmeans(m,v,c,lo,T,eref,U,K,coarse=False):
    B=len(U)//K
    ii,jj=np.triu_indices(K,1)
    # The two half grids may meet. Row sums of the high field covariance are
    # bounded by d*(1+coth(w h/2)); one additional d compared with a uniform grid.
    h=.5*T/v.shape[1]
    c0,d,w=hi(m.R,m.L)
    def scale(h,join):
        dh=h*d*(join+1/np.tanh(w*h/2))
        return h*dh/(1-dh*(29*(c0+m.b.wick)-m.r))
    cost=c.sum(1)*(scale(h,1)/scale(h/2 if coarse else h,0))
    def both(z):
        y=z.reshape(B,K)
        return y[:,ii]+y[:,jj]
    a,b=.5*T*(v.mean(1)-eref)
    aa=both(a);bb=both(b);ea=np.exp(-aa);eb=np.exp(-bb)
    lower=.5*(ea*(1+aa-bb)+eb*(1+bb-aa))
    split=.5*(ea+eb)
    upper=.5*(np.exp(np.minimum(-T*(lo-eref),-aa+both(cost[0])))+np.exp(np.minimum(-T*(lo-eref),-bb+both(cost[1]))))
    assert np.all(upper>=lower-1.e-10)
    f=U.reshape(B,K);p=f[:,ii]*f[:,jj]
    return np.stack([np.where(p>=0,upper,lower)*p,np.where(p>=0,lower,upper)*p,split*p,np.abs(p)*split,np.abs(p)*(upper-split)]).mean(2)
def guided(m,score,x,T,N,rng,scale=.9):
    # Proposal is an exact reweighting of the free OU transitions even with random offsets.
    dt=T/N
    a,b=np.sort(rng.random(2)*dt)
    t=np.stack((np.arange(N)*dt+a,np.arange(N)*dt+b),1).ravel()
    ds=np.diff(np.r_[0.,t,T])
    LR=np.zeros(len(x))
    n=score.n
    H=np.empty((2*N,len(x),m.n))
    for j,h in enumerate(ds):
        r=np.exp(-m.w*h)
        sd=np.sqrt(-np.expm1(-2*m.w*h)/(2*m.a))
        if j%3==0:force=score(x)
        z=rng.standard_normal(x.shape)
        drift=-scale*force*sd[:n]
        LR-=np.sum((z[:,:n]+.5*drift)*drift,axis=1)
        z[:,:n]+=drift
        x=x*r+sd*z
        if j<2*N:H[j]=x
    z=H.reshape(N,2,len(x),m.n).transpose(1,0,2,3)
    if rng.random()<.5:z=z[::-1]
    return z,x,np.exp(LR)
