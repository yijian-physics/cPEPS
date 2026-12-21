"""Zero-momentum torus ratios at the fixed sphere intercept, from untrimmed projected matrices."""
from params import *
import csv
from scipy.linalg import eigvalsh
from scalar import jack,se
names=['even1_over_odd1','odd2_over_odd1']
def write(name,rows):
 with open(root/'results'/name,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def getdata(k):
 return np.stack([np.load(root/'samples'/f'K{k}_{i:04}.npz')['G'] for i in range(512)]).reshape(256,2,3,8,8).swapaxes(0,1)
def energy(a,dm):
 v=a.reshape(-1,4,3,8,8).sum(1)
 S,H,V=np.moveaxis(jack(v),1,0)
 H=H+dm*V
 B=np.linalg.inv(np.linalg.cholesky(S))
 C=B@H@B.swapaxes(-1,-2)
 E=np.linalg.eigvalsh(.5*(C+C.swapaxes(-1,-2)))
 ref=eigvalsh(.5*(H[0]+H[0].T),.5*(S[0]+S[0].T))
 np.testing.assert_allclose(ref,E[0],rtol=1.e-10,atol=1.e-10)
 return E
def ratios(ge,go,dm=0.):
 ee=energy(ge,dm);eo=energy(go,dm)
 ref=eo[:,0]-ee[:,0]
 x=ee[:,1]-ee[:,0];y=eo[:,1]-ee[:,0]
 assert np.all(ref>0) and np.all(x>0) and np.all(y>0)
 return np.column_stack([x/ref,y/ref,ref,x,y])
def diagnostics(z):
 delta=z[1:]-z[0];var=(z[1:]-z[1:].mean())**2;var=var/var.sum()
 j=var.argmax();half=len(delta)//2
 return dict(peak_block='AB'[j//half]+str(j%half),peak_share=var[j],top5_share=np.sort(var)[-5:].sum(),delete_shift=delta[j])
def run(kmax):
 matrices={k:getdata(k) for k in range(12,kmax+1)}
 full=[];paired=[];changes=[];reps={};data={};weights=[]
 with open(root/'results'/'batches.csv') as f:
  for r in csv.DictReader(f):
   if r['stage']=='prod':weights.append([float(r['sumw']),float(r['sumw2'])])
 W=np.array(weights).reshape(256,2,2)
 for N in [16384,32768,65536]:
  n=N//256
  w,w2=W[:n].sum(axis=(0,1))
  for K in range(13,kmax+1):
   even=K-K%2;odd=K-1+K%2
   g=[matrices[i][:,:n] for i in (even,odd)]
   res=ratios(*g);err=se(res);reps[f'K{K}_{N}']=res
   cov=np.cov(res[1:,:2],rowvar=False,ddof=0)*(len(res)-2)
   np.testing.assert_allclose(np.diag(cov),err[:2]**2,rtol=1e-11)
   streams=[ratios(*(a[r:r+1] for a in g)) for r in (0,1)]
   halves=[ratios(*(a[:,sl] for a in g)) for sl in (slice(n//2),slice(n//2,n))]
   minus=ratios(*g,dm=-Mse)[0];plus=ratios(*g,dm=Mse)[0]
   data[N,K]=res
   for i,name in enumerate(names):
    a,b=streams;h,j=halves
    z=(a[0,i]-b[0,i])/np.hypot(se(a)[i],se(b)[i])
    zhalf=(h[0,i]-j[0,i])/np.hypot(se(h)[i],se(j)[i])
    row=dict(K=K,N=N,ratio=name,value=res[0,i],se=err[i],ratio_cov=cov[0,1],ratio_corr=cov[0,1]/err[0]/err[1],at_minus_Mse=minus[i],at_plus_Mse=plus[i],mass_shift_halfspan=(plus[i]-minus[i])/2,
      A=a[0,i],A_se=se(a)[i],B=b[0,i],B_se=se(b)[i],stream_z=z,halves_z=zhalf,**diagnostics(res[:,i]),
      numerator_gap=res[0,3+i],numerator_gap_se=err[3+i],odd1_gap=res[0,2],odd1_gap_se=err[2],
      R=RAD,m=M,m_se=Mse,ess=w*w/w2,block_size=512,training=12288,vacuum_training=128*NV,pilots_each=8192,cutoff=CUTOFF,real_modes=REAL,selected_even=8,selected_odd=8)
    full.append(row)
    if N==65536:print(K,name,'%.8f +- %.8f mass %+.8f max %.1f%% %s AB %.3f halves %.3f'%(res[0,i],err[i],row['mass_shift_halfspan'],100*row['peak_share'],row['peak_block'],z,zhalf))
   for prev in range(13,K):
    diff=res-data[N,prev];dse=se(diff)
    for c,level in enumerate(['odd1','even1','odd2'],start=2):
     changes.append(dict(N=N,K=K,previous=prev,level=level,shift=diff[0,c],paired_se=dse[c]))
    if K==prev+1:
     if K%2==1:np.testing.assert_array_equal(diff[:,3],0.)
     else:np.testing.assert_allclose(diff[:,2],diff[:,4],rtol=0,atol=1e-14)
    for i,name in enumerate(names):
     paired.append(dict(N=N,K=K,previous=prev,ratio=name,shift=diff[0,i],paired_se=dse[i],z=diff[0,i]/dse[i],**diagnostics(diff[:,i])))
     if N==65536 and K-prev in (1,2):print(' paired',K,prev,name,'%.7f +- %.7f'%(diff[0,i],dse[i]))
 write('ctns_T20_ratios.csv',full)
 write('paired.csv',paired)
 write('gap_changes.csv',changes)
 save(root/'results'/'jackknife.npz',**reps)
if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else 17)
