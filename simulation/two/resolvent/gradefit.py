"""Fit and validate harmonic polynomials on disjoint proposals."""
from graded import *
from report import spectrum,table
import csv
keys=[str(j)+str(p) for j in range(7) for p in range(2)]
def training(bases,train,grade,method='right',threshold=1.e-9):
    coeff={}
    for key in keys:
        ii=np.where(bases.cost[key]<=grade)[0]
        S,H,V=train[key][:,ii][:,:,ii]
        D=1/np.sqrt(np.diag(S))
        d,W=la.eigh(S*D*D[:,None])
        use=d>threshold*d.max()
        W=W[:,use]*D[:,None]/np.sqrt(d[use])
        A=W.T@H@W
        if method=='sym':
            E,U=la.eigh((A+A.T)/2)
        else:E,U=la.eig(A)
        names=np.argsort(E.real)
        X=[]
        for j in names:
            if E[j].imag<0:continue
            X.append(U[:,j].real)
            if E[j].imag>0:X.append(U[:,j].imag)
            if len(X)>=8:break
        R=np.zeros((len(bases.cost[key]),8))
        R[ii]=W@np.array(X[:8]).T
        coeff[key]=R
    return coeff
