from fitpath import *
def file(r,l):return fitdir/f'f{key(r,l)}.json'
def masslaw():
 r=np.array([1.5,2,2.5,3])
 y=np.array([load(file(a,int(8*a)))['mass'] for a in r])
 X=np.c_[np.ones(4),1/r**2]
 p=np.linalg.lstsq(X,y,rcond=None)[0]
 return dict(r=r,y=y,p=p,residuals=y-X@p)
def testpair(pair):
 r,l=pair;k=key(r,l);s=load(file(r,l));B=np.load(fitdir/f'b{k}.npy')
 c=dev(r,l)
 D=np.array(s['metric'])[:,-4:]
 a,b=load(base/'law.json')['p']
 d=a+b/r**2-c.m0
 u=np.array(s['states']['m4']['t'])
 path={}
 for j in (0,1,-1):
  dm=d+j*s['h']
  v,opt=step(c,B,u,D,dm)
  if j==0:u=v
  path[str(j)]=dict(**record(c,B,v,dm),opt=opt)
 write(fitdir/f'pred{k}.json',path)
 print(k,d,path['0']['y'][1:4],path['0']['opt']['grad'],flush=True)
if __name__=='__main__':
 info=masslaw();print(info,flush=True);write(base/'law.json',info)
 with ProcessPoolExecutor(3) as ex:list(ex.map(testpair,[(r,int(8*r)) for r in [1.5,2,2.5,3,3.5,4]]))
