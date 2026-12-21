"""Reuse the original R=3 HMC proposal streams. Freeze the exact saved VMC pair."""
from state import *
import csv
work=here/'compare'; dest=work/'data'; tmp=work/'cache'
def setup():
 global m,model,rad,quart,coef,shift
 m=physical()
 with open(work/'coefficients.csv') as f:
    row=next(r for r in csv.DictReader(f) if r['model']=='Q3+leg' and r['fit']=='VMC')
 coef=np.array([float(row[k]) for k in ['Q3','leg']])
 assert np.allclose(coef,[-.13753264976928004,.8311878482057543],atol=1.e-15,rtol=0.)
 rad=m.b.F**2*(.5/m.w)**3
 quart=dict(t=0.,L=72,power=-.25,kind='v4',deg=4)
 shift=delta(m)
def simple(x):
 # m.calc returns the correction after conjugating with the Gaussian.
 feats=m.feats(x,[quart],'d')
 vec=np.r_[coef[0]*rad[np.arange(73)**2],coef[1]]
 u,e,z=m.calc(x,feats,vec)
 return u,e,z
def one(j):
 path=tmp/f'field{j}.npz'
 if path.exists():return
 seed=(205000-1-j if j<0 else (263000+j if j<192 else 956000+j))
 x,ll=source(seed,m)
 u,k,z=simple(x)
 e=k+energy(m,x)+.5*m.r*m.area*shift+7.25*m.area*shift**2
 w=np.exp(ll-2*u)
 h=x[:,:100]*m.w[:100]+z[:,:100]*np.sqrt(m.A[:100])
 V=.5*((x*x)@m.b.F**2-m.area*m.b.wick+m.area*shift)
 np.savez(path,x=x[:,:100],h=h,w=w,e=e,V=V)
 return j,round(w@e/w.sum(),5),round(w.sum()**2/(w@w),1)
def old(j):
 path=tmp/f'old{j}.npz'
 if path.exists():return
 x,ll=source(263000+j,m)
 w=np.exp(ll-2*model.U(x)-2*mid)
 np.testing.assert_allclose([w.sum(),w@w],[checks[k][j] for k in ('W','W2')],rtol=1e-10)
 np.savez(path,w=w)
 return j
if __name__=='__main__':
 setup();tmp.mkdir(exist_ok=True);dest.mkdir(exist_ok=True)
 if sys.argv[1]=='old':
    from report import get
    model=Ground('energy112');checks=get('spectra')
    mid=float(np.load(out/'energy112_center.npz')['mid'])
 parallel(old if sys.argv[1]=='old' else one,range(*map(int,sys.argv[3:])),int(sys.argv[2]))
