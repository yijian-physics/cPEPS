from cross import *
folder=base/'repeat'
def new(st,name,n,seed):
 dest=base/'runs'/name
 dest.mkdir(exist_ok=True)
 out=tmp/name
 sg.generate([st],out,seed,n,384)
 for f in ('receipt.json','MANIFEST.json','progress.json'):shutil.copyfile(out/f,dest/f)
def orig(i):
 return load((cal if i!=175 else folder)/f'p{i}.json')['states']['ctns']
def extend():
 r=1.75;l=21
 st=state(r,l);new(st,'pre175',3072,1893345)
 z=np.load(tmp/'pre175/samples_L21.npy',mmap_mode='r').reshape(-1,2,2,484)
 c=Cache(r,l,z,batch=24)
 a=np.mean([load(pdir/f'a{k}.json')['origin'] for k in ('15_18','20_24')],0)
 B=train(c,a)
 w,S,u=makeH(c,B,a)
 reg=regular(c)*.65*max(1.,-2*min(w)/.65)
 D=np.linalg.inv(np.linalg.cholesky(u['H']+np.diag(reg))).T
 q=shifted(c,z,.18);g,m=specs(r)['ctns']
 obj,b,dr,dg=convert(q,B,g,m)
 y=solve(obj,b,a,a,D,reg,0)
 y.update(dr=dr,dg=dg,g=g,m=m,delta=.18)
 y['stencil']={str(j):solve(obj,b,a,y['t'],D,reg,.01*j) for j in (-1,1)}
 print('extension, energy only',y['valid'],y['opt'],flush=True)
 write(folder/'p175.json',dict(origin=a,D=D,reg=reg,r=r,l=l,states={'ctns':y}))
def draw_rep(i):
 if i==175:extend()
 r=i/100;l=int(12*r)
 s=orig(i)
 st=set_theta(state(r,l),s['theta'])
 new(st,'b'+str(i),2048,1893500+i)
 new(st,'z'+str(i),6144,2893500+i)
if __name__=='__main__':
 with ProcessPoolExecutor(4) as ex:list(ex.map(draw_rep,[100,125,150,175]))
