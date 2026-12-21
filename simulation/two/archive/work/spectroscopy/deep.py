from lift import *
ladder=[(23,10,4),(23,10,5),(23,10,6),(25,10,6)]
def sl(l):return slice(l*l,(l+1)**2)
class Deep(Lift):
 Ktop=25
 localmax=6
 def __init__(self,i):
    super().__init__(i)
    for j in range(4):
        for l in range(7):
            for k in range(1,7):
                if max(l,k)<4 or (l+k+j)%2 or not abs(l-k)<=j<=k+l:continue
                G,norm=gaunt(j,l,k,self.m.R)
                for y in (0,1):
                    for r in (2,3):
                        self.ch[j].append((r+1,0,5,(len(self.ad),)))
                        self.ad.append((j,l,k,y,r,G,norm,self.terms[y][1][2]))
    self.sh=[]
    for j in range(4):
        for a in (1,2):
            P=[]
            for b in range(abs(j-a),j+a+1,2):
                G,norm=gaunt(j,b,a,self.m.R)
                P.append((sl(b),norm*G.reshape(2*j+1,-1).T))
            for y in (0,1,2):
                for r in (2,3,4):
                    self.ch[j].append((r+2,0,6,(len(self.ad)+len(self.sh),)))
                    self.sh.append((j,a,y,r,P))
    for key in keys:
        j,s=map(int,key);arr=[]
        for b,(r,t,grade,idx) in enumerate(self.ch[j]):
            if grade<5:continue
            p0=(r+s)%2
            for p in range(p0,p0+(4 if (grade==6 and r<=5) else 2),2):
                arr.append((b,p,t+p0,r+p,grade))
        self.info[key]=np.vstack((self.info[key],arr))
    self.ids={key:[np.flatnonzero((v[:,2]<=K)&(v[:,3]<=D)&(v[:,4]<=r)) for K,D,r in ladder] for key,v in self.info.items()}
 def extra(self,x,h,loc):
    out=super().extra(x,h,loc)
    for j,a,y,r,P in self.sh:
        sa=sl(a);sj=sl(j);A=self.m.A[a*a];f=self.terms[y][1][2]
        X=x[:,sa]
        Q=((X**2).sum(1)-(2*a+1)/(2*self.m.a[a*a]))[:,None]
        R=(2*(X*h[:,sa]).sum(1)-A*(2*a+1))[:,None]
        Z=loc[y][:,r-2,0,sj];W=loc[y][:,r-2,1,sj]
        D=Z*R+W*Q
        for sb,G in P:
            u=loc[y][:,r-3,0,sb] if r>=3 else x[:,sb]*f[sb]
            D-=2*A*f[a*a]*r*((u[:,:,None]*X[:,None,:]).reshape(len(x),-1)@G)
        out.append((Q*Z,D))
    return out
if __name__=='__main__':
 import operators
 operators.Basis=Deep
 operators.check(150);operators.check(300)
