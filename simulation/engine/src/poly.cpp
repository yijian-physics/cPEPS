#include <cmath>
#include <vector>
#include <algorithm>
using V=double __attribute__((vector_size(64)));
struct pairv {V f,d;};
extern "C" void eval(int B,int ni,int nmon,int nops,int m,int n,
 const int *hm,const int *ptr,const int *index,const double *val,const int *output,
 const double* x,const double* h,const double* lap,const double* e, double* P,double* D){
 std::vector<pairv> w(nmon+nops),u(ni);
 double s[64],t[64];for(int i=0;i<64;i++){s[i]=sqrt(double(i));t[i]=1./sqrt(double(i+1));}
 for(int b=0;b<B;b+=8){
  for(int i=0;i<ni;i++)for(int k=0;k<8;k++){u[i].f[k]=x[(b+k)*ni+i];u[i].d[k]=h[(b+k)*ni+i];}
  w[0].f=V{}+1.; w[0].d=V{};
  for(int a=1;a<nmon;a++){
   int i=hm[4*a],j=hm[4*a+1],l=hm[4*a+2],q=hm[4*a+3]-1;
   w[a].f=(u[i].f*w[j].f-s[q]*w[l].f)*t[q];
   w[a].d=(u[i].d*w[j].f+u[i].f*w[j].d-s[q]*(w[l].d+lap[i]*w[l].f))*t[q];
  }
  for(int a=0;a<nops;a++){
   V f={},d={};
   for(int k=ptr[a];k<ptr[a+1];k++){
    auto &r=w[index[2*k]],&v=w[index[2*k+1]];double c=val[k];
    f+=c*r.f*v.f;d+=c*(r.d*v.f+r.f*v.d);
   }
   w[nmon+a]={f,d};
  }
  V energy={};for(int k=0;k<8;k++)energy[k]=e[b+k];
  for(int j=0;j<m;j++){
   for(int a=0;a<n;a++){
    auto &p=w[output[2*a]+j],&q=w[output[2*a+1]];
    V f=p.f*q.f,d=p.f*q.d+q.f*p.d+energy*f;
    for(int k=0;k<8;k++){
     int id=((b+k)*m+j)*n+a;P[id]=f[k];D[id]=d[k];
    }
   }
  }
 }
}
