"""Both time orientations of the loop form a proposal mixture. Potential and free law are unchanged."""
from pathlib import Path
import sys
# Average the sixteen Gaussian proposal densities using the original transform library.
src=Path(__file__).with_name('trace_mix.py').read_text().split("if __name__")[0]
src=src.replace("score=Score(m);","score=Score(m,K=band,kind=kind);")
src=src.replace("assert np.max(abs(logw-old))","if old is not None:assert np.max(abs(logw-old))")
src=src.replace("        del forces",'''        # Reversal followed by inverse twist on the wrapped part.
        def reverse(v):
            a=v[:,:,:n]
            rev=a[:0:-1]*cs[:,:n]-a[:0:-1, :, :][:,:,ix[:n]]*sn[:,:n]
            return np.concatenate((a[:1],rev),axis=0)
        back=mixw(reverse(z),reverse(forces),cs,-sn,ix,g,sd,left,right,dev,m.w,h,shift,-.5*np.log(den).sum(1),None,8)
        forward=logw
        logw=np.log(2.)-np.logaddexp(-logw,-back)
        del forces''')
src=src.replace('d=np.array([w,d[1:].mean(0),np.exp(np.minimum(0.,logw)),v.mean(0)])','d=np.array([w,np.exp(forward+T*(eref-v.mean(0))),np.exp(np.minimum(0.,logw)),v.mean(0)])')
src=src.replace('shift=shift,eref=eref','shift=shift,eref=eref,band=band,kind=kind')
exec(src)
if __name__=='__main__':
    band,kind,nblock,j,seed=map(int,sys.argv[1:6]);key=sys.argv[6]
    loop(300,33,240,3.3,40,nblock,j,key,1,float(sys.argv[7]),seed)
