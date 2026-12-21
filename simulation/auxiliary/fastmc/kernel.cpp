// Exact l<=L spherical transform, θ Gauss and longitude N>4L using FFTW.
// Build g++ -O3 -march=native -ffast-math -fPIC -shared kernel.cpp -l:libfftw3.so.3 -o kernel.so
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
extern "C" {
typedef struct { int n,is,os; } fftw_iodim;
void* fftw_plan_guru_split_dft(int,const fftw_iodim*,int,const fftw_iodim*,double*,double*,double*,double*,unsigned);
void fftw_execute_split_dft(void*,double*,double*,double*,double*);
void fftw_destroy_plan(void*);
}
using V=double __attribute__((vector_size(64)));
struct F { V x,y;
 F operator+(F z)const{return {x+z.x,y+z.y};}
 F operator-(F z)const{return {x-z.x,y-z.y};}
 F operator*(double a)const{return {x*a,y*a};}
};
inline F timesi(F a){return {-a.y,a.x};}
constexpr int B=256;
struct Map {
 int L,N,W,n;
 void *plan;
 alignas(64) V A[B],C[B],X[B],Y[B];
 std::vector<F> q,gg,wrk,grad;
 std::vector<int> offset;
 std::vector<double> b;
 Map(int l,int width,double* polar):L(l),N(width),W(2*l+1),n((l+1)*(l+1)),q(n),gg(n),wrk(W*W),grad(W*W),offset(W),b(n*(l+1)){
  fftw_iodim dim[2]={{N,8,8},{8,1,1}};
  plan=fftw_plan_guru_split_dft(1,dim,1,dim+1,(double*)A,(double*)C,(double*)X,(double*)Y,64);
  int ix=0;
  for(int k=0;k<W;k++){
   int m=(k+1)/2; offset[k]=ix;
   for(int l=m;l<=L;l++){
    for(int a=0;a<=L;a++) b[ix*(L+1)+a]=polar[(k*(L+1)+l)*W+a];
    ix++;
   }
  }
 }
 ~Map(){fftw_destroy_plan(plan);}
 void apply(double* z,double* p,double* u,double* c,double* weight,double* val,double* gz){
  for(int k=0;k<W;k++){
   int m=(k+1)/2; int base=offset[k];
   for(int l=m;l<=L;l++){
    int j=l*l+k;
    F &v=q[base+l-m];
    for(int r=0;r<4;r++){
     auto a=z+(4*r)*n+j;
     double x=p[4*j]*a[0]+p[4*j+1]*a[n],y=p[4*j+2]*a[0]+p[4*j+3]*a[n];
     double dx=u[4*j]*a[2*n]+u[4*j+1]*a[3*n],dy=u[4*j+2]*a[2*n]+u[4*j+3]*a[3*n];
     v.x[r]=x+dx;v.x[r+4]=x-dx;v.y[r]=y+dy;v.y[r+4]=y-dy;
    }
   }
   for(int a=0;a<=L;a++){
    F e={},o={};int j=base;
    for(;j<base+L-m;j+=2){
     e=e+q[j]*b[j*(L+1)+a];o=o+q[j+1]*b[(j+1)*(L+1)+a];
    }
    if(j==base+L-m)e=e+q[j]*b[j*(L+1)+a];
    wrk[a*W+k]=e+o;wrk[(W-1-a)*W+k]=e-o;
   }
  }
  V S={};
  for(int a=0;a<W;a++){
   F* w=wrk.data()+a*W;
   F* g=grad.data()+a*W;
   A[0]=w[0].x;C[0]=w[0].y;
   for(int k=1;k<=L;k++){
    F h=(w[2*k-1]+timesi(w[2*k]))*.5, d=(w[2*k-1]-timesi(w[2*k]))*.5;
    A[k]=h.x; C[k]=h.y; A[N-k]=d.x; C[N-k]=d.y;
   }
   for(int k=L+1;k<N-L;k++)A[k]=C[k]=V{};
   fftw_execute_split_dft(plan,(double*)A,(double*)C,(double*)X,(double*)Y);
   V s={}; double wt=weight[a];
   for(int k=0;k<N;k++){
    V x=X[k],y=Y[k],xx=x*x,xy=x*y,yy=y*y;
    V dx=x*(4*c[0]*xx+3*c[1]*xy+2*c[2]*yy)+c[3]*y*yy;
    V dy=c[1]*x*xx+y*(2*c[2]*xx+3*c[3]*xy+4*c[4]*yy);
    s+=.25*(x*dx+y*dy)+c[5]*xx+c[6]*xy+c[7]*yy;
    A[k]=dx+2*c[5]*x+c[6]*y;C[k]=dy+c[6]*x+2*c[7]*y;
   }
   S+=s*wt;
   fftw_execute_split_dft(plan,(double*)C,(double*)A,(double*)Y,(double*)X);
   g[0]=F{X[0],Y[0]}*wt;
   for(int k=1;k<=L;k++){
    F h={X[k],Y[k]},d={X[N-k],Y[N-k]};
    g[2*k-1]=(h+d)*(.5*wt);
    g[2*k]=timesi(d-h)*(.5*wt);
   }
  }
  for(int r=0;r<4;r++)val[r]=S[r]+S[r+4];
  for(int k=0;k<W;k++){
   int m=(k+1)/2; int base=offset[k];
   alignas(64) F e[B/2],o[B/2];
   for(int a=0;a<L;a++){
    e[a]=grad[a*W+k]+grad[(W-1-a)*W+k];o[a]=grad[a*W+k]-grad[(W-1-a)*W+k];
   }
   e[L]=grad[L*W+k];o[L]=F{};
   for(int l=m;l<=L;l++){
    F* v=((l-m)%2)?o:e;
    int idx=base+l-m,j=l*l+k;
    F f={},h={}; int a=0;
    for(;a<L;a+=2){f=f+v[a]*b[idx*(L+1)+a];h=h+v[a+1]*b[idx*(L+1)+a+1];}
    if(a==L)f=f+v[a]*b[idx*(L+1)+a];
    f=f+h;
    for(int r=0;r<4;r++){
     auto d=gz+(4*r)*n+j;
     double x=f.x[r]+f.x[r+4],y=f.y[r]+f.y[r+4],dx=f.x[r]-f.x[r+4],dy=f.y[r]-f.y[r+4];
     d[0]=p[4*j]*x+p[4*j+2]*y;d[n]=p[4*j+1]*x+p[4*j+3]*y;
     d[2*n]=u[4*j]*dx+u[4*j+2]*dy;d[3*n]=u[4*j+1]*dx+u[4*j+3]*dy;
    }
   }
  }
 }
};
extern "C" Map* init_map(int l,int width,double* b){return new Map(l,width,b);}
extern "C" void free_map(Map* p){delete p;}
extern "C" void run_map(Map* p,double* z,double* plus,double* minus,double* c,double* w,double* val,double* gz){p->apply(z,plus,minus,c,w,val,gz);}
