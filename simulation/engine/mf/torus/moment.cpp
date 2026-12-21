#include <vector>
#include <algorithm>
#include <cmath>
using G=void(*)(int,int,int,int,int,int,double,const double*,int,const double*,int,double,double*,int);
extern "C" void moments(G gemm,int b,int l,int m,double V,const double*Y,const int*ix,const double *x,const double *z,double *out){
 int p=m*m,n=l*l;
 std::vector<double> buf(n+l*m+3*p);
 double *a=buf.data(),*tmp=a+n,*u=tmp+l*m,*v=u+p,*t=v+p;
 auto fw=[&](const double *r,double *s){
  for(int i=0;i<n;i++)a[i]=r[ix[i]];
  gemm(101,111,111,l,m,l,1.,a,l,Y,m,0.,tmp,m);
  gemm(101,112,111,m,m,l,1./sqrt(V),Y,m,tmp,m,0.,s,m);
 };
 auto bw=[&](double*r){
  gemm(101,111,111,l,m,m,1.,Y,m,r,m,0.,tmp,m);
  gemm(101,111,112,l,l,m,1.,tmp,m,Y,m,0.,a,l);
  double s=0;
  #pragma omp simd reduction(+:s)
  for(int i=0;i<n;i++)s+=a[i]*a[i];
  return s*V/(double(p)*p);
 };
 for(int j=0;j<b;j++){
  fw(x+j*n,u);if(z)fw(z+j*n,v);
  double A=0,B=0,C=0,D=0,E=0,F=0;
  #pragma omp simd reduction(+:A,B,C,D,E,F)
  for(int i=0;i<p;i++){
   double r=u[i]*u[i];A+=r;B+=r*r;C+=r*r*r;t[i]=u[i]*r;
   if(z){double s=v[i]*v[i];D+=s;E+=s*r;F+=s*r*r;v[i]*=r;}
  }
  double w=V/p;
  out[j*8]=A*w;out[j*8+1]=B*w;out[j*8+2]=C*w;
  out[j*8+3]=D*w;out[j*8+4]=E*w;out[j*8+5]=F*w;
  out[j*8+6]=C*w-bw(t);out[j*8+7]=z?F*w-bw(v):0.;
 }
}
