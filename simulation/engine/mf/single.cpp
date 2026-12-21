#include <algorithm>
#include <cmath>
#include <vector>
#include <cstring>
using namespace std;
using V=double __attribute__((vector_size(64)));
struct Harm {
 int G,D,P,M,n;
 const double *z,*w;
 vector<double> trig;
 vector<V> u,t;
 Harm(int g,int m,int p,const double* pol,const double* wt):G(g),D(2*g+1),P(p),M(m),n((M+1)*(M+1)),z(pol),w(wt),
   trig((g+1)*(2*M+1)),u(n),t(D*(2*M+1)){
    for(int j=0;j<=G;j++){
      double a=(j+.5)*M_PI/(2*G+2);
      for(int l=1;l<=M;l++){
        trig[j*(2*M+1)+2*l-1]=cos(l*a);
        trig[j*(2*M+1)+2*l]=sin(l*a);
      }
    }
 }
 // Synthesis and weighted adjoint share the same Legendre tables.
 void forward(int L,const V* co,V* y){
    const int len=2*L+1;
    for(int k=0;k<len;k++){
       int m=(k+1)/2;
       V e[256],o[256];
       for(int i=0;i<=G;i++)e[i]=o[i]=V{};
       for(int l=m;l<=L;l++){
         int j=l*l+k; const double* p=z+j*(G+1);
         V a=co[j]; V* b=(l-m)%2?o:e;
         for(int i=0;i<=G;i++)b[i]+=a*p[i];
       }
       for(int i=0;i<G;i++){t[i*len+k]=e[i]+o[i];t[(2*G-i)*len+k]=e[i]-o[i];}
       t[G*len+k]=e[G];
    }
    for(int i=0;i<D;i++){
      const V *a=t.data()+i*len;
      for(int j=0;j<=G;j++){
        const double* b=trig.data()+j*(2*M+1);
        V p=a[0],q={},r={},s={};
        for(int k=1;k<=L;k+=2){
          r+=a[2*k-1]*b[2*k-1];s+=a[2*k]*b[2*k];
          if(k<L){p+=a[2*k+1]*b[2*k+1];q+=a[2*k+2]*b[2*k+2];}
        }
        V* c=y+i*P+4*j;
        c[0]=(p+q)+(r+s);c[1]=(p-q)+(r-s);c[2]=(p+q)-(r+s);c[3]=(p-q)-(r-s);
      }
    }
 }
 void backward(int L,const V* y,V* co){
    const int len=2*L+1;
    for(int i=0;i<D;i++){
      V a[596]; for(int k=0;k<len;k++)a[k]=V{};
      for(int j=0;j<=G;j++){
        const V* c=y+i*P+4*j; const double* b=trig.data()+j*(2*M+1);
        V p=(c[0]+c[1])+(c[2]+c[3]),q=(c[0]-c[1])+(c[2]-c[3]),r=(c[0]+c[1])-(c[2]+c[3]),s=(c[0]-c[1])-(c[2]-c[3]);
        a[0]+=p;
        for(int k=1;k<=L;k+=2){
          a[2*k-1]+=r*b[2*k-1];a[2*k]+=s*b[2*k];
          if(k<L){a[2*k+1]+=p*b[2*k+1];a[2*k+2]+=q*b[2*k+2];}
        }
      }
      for(int k=0;k<len;k++) t[i*len+k]=a[k]*w[min(i,2*G-i)];
    }
    for(int k=0;k<len;k++){
      int m=(k+1)/2;V e[256],o[256];
      for(int i=0;i<G;i++){
        V p=t[i*len+k],q=t[(2*G-i)*len+k];e[i]=p+q;o[i]=p-q;
      }
      e[G]=t[G*len+k];o[G]=V{};
      for(int l=m;l<=L;l++){
        int j=l*l+k;const double* p=z+j*(G+1);
        V* b=(l-m)%2?o:e;V a={},v={};
        int i=0;for(;i<G;i+=2){a+=p[i]*b[i];v+=p[i+1]*b[i+1];}
        if(i==G)a+=p[i]*b[i];co[j]=a+v;
      }
    }
 }
};
struct Site{
 int l,band[6],n;
 const double* f;
 double c,d;
 Harm h;
 Site(int a,int g,int m,int p,int* b,const double*z,const double*w,const double*ff,double C,double D):l(a),n((a+1)*(a+1)),f(ff),c(C),d(D),h(g,m,p,z,w){
  for(int i=0;i<6;i++)band[i]=b[i];
 }
};
extern "C" void* makesite(int l,int g,int m,int p,int*b,const double*z,const double*w,const double*f,double c,double d){
 return new Site(l,g,m,p,b,z,w,f,c,d);
}
extern "C" void free_site(Site* s){delete s;}
static inline int sq(int x){return x*x;}
extern "C" void compute(int B,int l,int R,int M,int* bands,Site** s,int* edges,double** arg,const double* om,const double* ra,double a0,const double* x,double* val,double* grad){
 int N=sq(l+1),big=sq(M+1),n[6]={1,N},d[6]={1,1,R,R,R,R},mx=0;
 for(int i=0;i<R;i++)mx=max(mx,s[i]->h.P*s[i]->h.D);
 vector<V> y(mx),h(mx),g(mx),u(mx),aux(big),X(N),Z(N);
 vector<vector<V>> fields(R);for(int a=0;a<R;a++)fields[a].resize(s[a]->h.D*s[a]->h.P);
 vector<V> C[6],E[6],A[6];
 for(int i=0;i<6;i++){
  if(i>=2)n[i]=sq(bands[i]+1);
  C[i].resize(n[i]*d[i]);E[i].resize(n[i]*d[i]);A[i].resize(n[i]*d[i]);
 }
 for(int row=0;row<B;row+=8){
  C[0][0]=V{}+a0;
  for(int j=0;j<N;j++){
   V t;for(int i=0;i<8;i++)t[i]=x[(row+i)*N+j];
   X[j]=t;C[1][j]=s[0]->f[j]*t;E[1][j]=om[j]*C[1][j];
  }

  for(int a=0;a<R;a++){
   Site& t=*s[a];Harm &r=t.h;int np=r.D*r.P;
   for(int j=0;j<t.n;j++)aux[j]=t.f[j]*X[j];r.forward(t.l,aux.data(),y.data());copy_n(y.begin(),np,fields[a].begin());

   for(int p=2;p<=5;p++){
    for(int j=0;j<np;j++){
     V b=y[j],v=V{}+1.,w=b;
     for(int k=2;k<p;k++){V z=b*w-((k-1)*t.c)*v;v=w;w=z;}
     g[j]=b*w-((p-1)*t.c)*v;

    }
    int k=t.band[p];
    r.backward(k,g.data(),aux.data());for(int j=0;j<sq(k+1);j++)C[p][j*R+a]=aux[j];

   }
  }
  int bidx=0;
  bidx=edges[0]+edges[1]+edges[2];for(int qout=3;qout<4;qout++){
   V value={},minusL={}; int high=0,first=6;
   bool use[6]={};
   for(int j=0;j<6;j++)fill(A[j].begin(),A[j].end(),V{});
   int count=edges[qout];
   for(int pair=0;pair<count;pair++,bidx++){
    int p=edges[4+3*bidx],q=edges[5+3*bidx],nl=edges[6+3*bidx],dp=d[p],dq=d[q];
    const double* K=arg[2*bidx],*J=arg[2*bidx+1];
    if(K){use[p]=use[q]=true;high=max(high,p);first=min(first,q);}
    for(int j=0;j<nl;j++)for(int i=j*j;i<sq(j+1);i++){
     const V* cp=&C[p][i*dp];const V* cq=&C[q][i*dq];
     V* ap=&A[p][i*dp];V* aq=&A[q][i*dq];
     V ss={};
     for(int a=0;a<dp;a++){
      const int id=(j*dp+a)*dq;
      V v={},t={};
      if(K){
       if(p!=q){for(int b=0;b<dq;b++){v+=K[id+b]*cq[b];aq[b]+=K[id+b]*cp[a];}}
       else {for(int b=0;b<dq;b++)v+=K[id+b]*cq[b];}
       ap[a]+=(p==q?2.:1.)*v;
      }
      if(false && J){for(int b=0;b<dq;b++)t+=J[id+b]*cq[b];ss+=cp[a]*t;}
     }
     minusL+=ss;
    }
   }
   for(int p=0;p<=5;p++)if(use[p]){
    for(int j=0;j<d[p]*n[p];j++){
     value+=A[p][j]*C[p][j];
    }
   }
   value*=.5;
   for(int j=0;j<N;j++)Z[j]=s[0]->f[j]*A[1][j];
   for(int a=0;a<R;a++){
    Site& t=*s[a]; Harm& r=t.h;int np=r.D*r.P;
    if(qout==0){
      V c=2.*A[2][a]/a0;
      for(int j=0;j<t.n;j++)Z[j]+=t.f[j]*t.f[j]*c*X[j];
      continue;
    }
    const auto& y=fields[a];
    fill(h.begin(),h.begin()+np,V{});
    for(int p=2;p<=high;p++)if(use[p]){
     int k=t.band[p];
     for(int j=0;j<sq(k+1);j++)aux[j]=A[p][j*R+a];
     r.forward(k,aux.data(),g.data());
     for(int j=0;j<np;j++){
      V b=y[j],v=V{}+1.,w=b;
      for(int k=2;k<p;k++){V z=b*w-((k-1)*t.c)*v;v=w;w=z;}
      h[j]+=double(p)*w*g[j];
     }
    }
    r.backward(t.l,h.data(),aux.data());for(int j=0;j<t.n;j++)Z[j]+=t.f[j]*aux[j];
   }
    for(int i=0;i<8;i++){
    val[(row+i)*8+qout]=value[i];val[(row+i)*8+4+qout]=minusL[i];
    for(int j=0;j<N;j++)grad[((row+i)*4+qout)*N+j]=Z[j][i]*ra[j];
   }
  }
 }
}
