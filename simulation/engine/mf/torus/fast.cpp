#include <cmath>
#include <vector>
#include <algorithm>
using namespace std;
using G=void(*)(int,int,int,int,int,int,double,const double*,int,const double*,int,double,double*,int);
// Y is a real periodic basis with unit mean square. All integrals use the volume V.
extern "C" void eval_layer(G gemm,int b,int n,int l,int m,int k,int h,int d,double V,double C,double D,
 const double *Y,const double *f,const int *ix,const double *K,const double *H,const double *x,double *out,double *g){
 int P=m*m,z=max(l,max(k,h)),Z=z*z;
 vector<double> buf(z*m+Z+(d+3)*P);
 double *tmp=buf.data(),*a=tmp+z*m,*q=a+Z,*y=q+(d+1)*P,*t=y+P;
 double w=V/P;
 auto fw=[&](int len,double *u,double *v){
  gemm(101,111,111,len,m,len,1.,u,len,Y,m,0.,tmp,m);
  gemm(101,112,111,m,m,len,1.,Y,m,tmp,m,0.,v,m);
 };
 auto bw=[&](int len,double *u,double *v){
  gemm(101,111,111,len,m,m,1.,Y,m,u,m,0.,tmp,m);
  gemm(101,111,112,len,len,m,1./P,tmp,m,Y,m,0.,v,len);
 };
 fill(q,q+P,1.);
 for(int j=0;j<b;j++){
  for(int i=0;i<l*l;i++)a[i]=x[j*n+ix[i]]*f[i];
  fw(l,a,q+P);
  for(int r=2;r<=d;r++){
   double *v=q+r*P;
   #pragma omp simd
   for(int i=0;i<P;i++)v[i]=q[P+i]*v[i-P]-(r-1)*C*v[i-2*P];
  }
  double val=0.,lap=0.; double *u=q+d*P;
  if(k==0){
   #pragma omp simd reduction(+:val,lap)
   for(int i=0;i<P;i++){val+=u[i];lap+=u[i-2*P];t[i]=d*u[i-P];}
   lap*=.5*d*(d-1)*D;
  }else{
   bw(k,u,a);
   for(int i=0;i<k*k;i++)a[i]*=K[i];
   fw(k,a,y);
   #pragma omp simd reduction(+:val,lap)
   for(int i=0;i<P;i++){val+=u[i]*y[i];lap+=u[i-2*P]*y[i];t[i]=2*d*u[i-P]*y[i];}
   lap*=d*(d-1)*D;
   if(!g){out[2*j]=w*val;out[2*j+1]=0.;continue;}
   bw(h,u-P,a);double z2=0;
   #pragma omp simd reduction(+:z2)
   for(int i=0;i<h*h;i++)z2+=a[i]*a[i]*H[i];
   lap+=d*d*P*z2;
  }
  out[2*j]=w*val;out[2*j+1]=w*lap;
  if(g){bw(l,t,a);for(int i=0;i<l*l;i++)g[j*l*l+i]=a[i]*V*f[i];}
 }
}
