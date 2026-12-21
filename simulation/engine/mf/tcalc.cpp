#include<cmath>
#include<vector>
#include<algorithm>
using namespace std;
using G=void(*)(int,int,int,int,int,int,double,const double*,int,const double*,int,double,double*,int);
extern "C" void trans(G gemm,int b,int n,int l,int m,int k,double V,double C,const double*Y,const double* f,const int*ix,const double*x,double*co,int back){
 int P=m*m,z=max(l,k),Z=z*z;double vol=sqrt(V);
 vector<double> buf(z*m+Z+P*7);
 double *tmp=buf.data(),*a=tmp+z*m,*q=a+Z,*t=q+P*6;
 auto fw=[&](int len,const double *u,double *v,double scl){
   gemm(101,111,111,len,m,len,1.,u,len,Y,m,0.,tmp,m);
   gemm(101,112,111,m,m,len,scl,Y,m,tmp,m,0.,v,m);
 };
 auto bw=[&](int len,double *u,double *v){
   gemm(101,111,111,len,m,m,1.,Y,m,u,m,0.,tmp,m);
   gemm(101,111,112,len,len,m,vol/P,tmp,m,Y,m,0.,v,len);
 };
 fill(q,q+P,1.);
 for(int j=0;j<b;j++){
  for(int i=0;i<l*l;i++)a[i]=x[j*n+ix[i]]*f[i];
  fw(l,a,q+P,1./vol);
  for(int r=2;r<=(back?4:5);r++){
   double *v=q+P*r;
   #pragma omp simd
   for(int i=0;i<P;i++)v[i]=q[P+i]*v[i-P]-(r-1)*C*v[i-2*P];
   if(!back)bw(k,v,co+(4*j+r-2)*k*k);
  }
  if(back){
   fill(t,t+P,0.);
   for(int r=2;r<=5;r++){
    fw(k,co+(4*j+r-2)*k*k,q+P*5,r);
    #pragma omp simd
    for(int i=0;i<P;i++)t[i]+=q[P*5+i]*q[P*(r-1)+i];
   }
   bw(l,t,a);
   for(int i=0;i<l*l;i++)co[j*l*l+i]=a[i]*f[i];
  }
 }
}
extern "C" void contract(G gemm,int N,int B,int D,const int *ix,const double*K,const double*C,double*Z){
 int j=0;
 while(j<N){
  int a=j;while(j<N && ix[a]==ix[j])j++;
  gemm(101,111,111,(j-a)*B,D,D,1.,C+a*B*D,D,K+ix[a]*D*D,D,0.,Z+a*B*D,D);
 }
}
