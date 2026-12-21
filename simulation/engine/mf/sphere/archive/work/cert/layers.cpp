// Quadrature for real SO(3) scalar insertions. Batch eight independent samples in a vector.
#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;
using V=double __attribute__((vector_size(64)));
struct Grid {
 int G,D,P,M,n;
 const double *z,*w;
 vector<double> trig;
 vector<V> u,t;
 Grid(int g,int m,const double* pol,const double* wt):G(g),D(2*g+1),P(4*g+4),M(m),n((M+1)*(M+1)),z(pol),w(wt),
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
       V e[128],o[128];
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
      V a[262]; for(int k=0;k<len;k++)a[k]=V{};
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
      int m=(k+1)/2;V e[128],o[128];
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
extern "C" void layer(int B,int L,int G,int M,int K,int H,int deg,
  double c,double d,const double *polar,const double *weight,const double *ff,
  const double *kk,const double *hh,const double* x,double* val,double* grad,double* lap){
  Grid a(G,M,polar,weight);const int n=(L+1)*(L+1),np=a.P*a.D;
  vector<V> y(np),z(np),q(np),rs(np),du(np);
  const int nk=(K+1)*(K+1),nh=(H+1)*(H+1);
  for(int row=0;row<B;row+=8){
    const int b=min(8,B-row);
    for(int j=0;j<n;j++){
      V t={};for(int i=0;i<b;i++)t[i]=x[(row+i)*n+j];
      a.u[j]=ff[j]*t;
    }
    a.forward(L,a.u.data(),y.data());
    V v={},h={};
    for(int i=0;i<np;i++){
      V u=y[i];V b0=V{}+1.,b1=u,t={};
      for(int k=2;k<=deg;k++){
        t=u*b1-((k-1)*c)*b0;
        if(k==deg)break;
        b0=b1;b1=t;
      }
      z[i]=t;du[i]=double(deg)*b1;rs[i]=double(deg*(deg-1))*b0;
    }
    if(K<0){
       for(int i=0;i<a.D;i++){
         V vv={},ll={};for(int j=i*a.P;j<(i+1)*a.P;j++){vv+=z[j];ll+=rs[j];}
         double w=weight[min(i,2*G-i)];v+=w*vv;h+=(.5*d*w)*ll;
       }
    }else{
       a.backward(K,z.data(),a.u.data());
       for(int j=0;j<nk;j++){
         V t=a.u[j];a.u[j]*=kk[j];v+=t*a.u[j];
       }
       a.forward(K,a.u.data(),q.data());
       a.backward(H,du.data(),a.u.data());
       for(int j=0;j<nh;j++){V t=a.u[j];h+=hh[j]*t*t;}
       for(int i=0;i<a.D;i++){
         V ll={};for(int j=i*a.P;j<(i+1)*a.P;j++){ll+=rs[j]*q[j];du[j]*=2.*q[j];}
         h+=(d*weight[min(i,2*G-i)])*ll;
       }
    }
    a.backward(L,du.data(),a.u.data());
    for(int j=0;j<n;j++){
      V t=ff[j]*a.u[j];for(int i=0;i<b;i++)grad[(row+i)*n+j]=t[i];
    }
    for(int i=0;i<b;i++){val[row+i]=v[i];lap[row+i]=h[i];}
  }
}
