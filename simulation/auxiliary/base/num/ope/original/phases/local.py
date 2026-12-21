from fit import *
def examine(pair):
 R,L=pair
 c=development(R,L);t,reg=init8(R,L)
 B=train(c,t)
 M,dm,y,v=prof(c,B,t)
 o=144
 e,g,v,d=fast(c,B,t,dm,o)
 H=hess(c,B,t,dm,o)
 w,Q=np.linalg.eigh(H/np.sqrt(reg[:,None]*reg))
 delta=.001
 G=(fast(c,B,t,dm+delta,o)[1]-fast(c,B,t,dm-delta,o)[1])/(2*delta)
 xm=(meas(M,c.R,dm+delta)[0][1]-meas(M,c.R,dm-delta)[0][1])/(2*delta)
 # X gradient on matched state including source refit
 def eval_at(t):return meas(chunks(c,B,t,o=o).mean(0),R,dm)[0][1]
 h=.0001
 xt=np.array([(eval_at(t+a)-eval_at(t-a))/(2*h) for a in np.eye(8)*h])
 def response(f):
  return -(Q/np.sqrt(reg[:,None]))@(((Q.T/np.sqrt(reg))@G)/(np.maximum(w,0.)+f))
 vv=[response(f) for f in [.1,.25,.5,1.,2.,4.]]
 slopes=xm+np.array(vv)@xt
 write(here/f'results/local{R}_{L}.json',dict(R=R,L=L,m=dm+c.m0,y=y,t=t,w=w,xm=xm,xt=xt,reg=reg,g=g,g_m=G,H=H,tangents=vv,slopes=slopes))
 print(R,L,'m',round(dm+c.m0,4),'Q',round(y[3],4),'w',np.round(w[:3],2),'xm',round(xm,3),'resp',slopes.round(3),flush=True)
if __name__=='__main__':
 with ProcessPoolExecutor(5) as ex:list(ex.map(examine,sets))
