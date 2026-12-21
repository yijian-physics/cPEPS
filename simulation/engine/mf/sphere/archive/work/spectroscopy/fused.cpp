#include "layers.cpp"
extern "C" void group(int B,int stride,int L,int G,int M,int deg,double c,double d,
const double *pol,const double *wt,const double *f,const int* kh,const double *local,const double* sp,const double* hh,const double* X,double* out,double* grad){
  Grid a(G,M,pol,wt);
  int np=a.P*a.D,n=(L+1)*(L+1),nm=a.n;
  vector<V> y(np),q(np),z(np),w(np),u(np),r(np);
  for(int row=0;row<B;row+=8){
    int b=min(8,B-row);
    for(int j=0;j<n;j++){
      V t={};for(int i=0;i<b;i++)t[i]=X[(row+i)*stride+j];
      a.u[j]=f[j]*t;
    }
    a.forward(L,a.u.data(),y.data());
    for(int j=0;j<np;j++){u[j]=V{}+1.;w[j]=y[j];r[j]=V{};}
    V val={},lap={};
    for(int k=2;k<=deg;k++){
      for(int j=0;j<np;j++)z[j]=y[j]*w[j]-(c*(k-1))*u[j];
      if(local[k]!=0.){
        for(int i=0;i<a.D;i++){
          V p={},s={};
          for(int j=i*a.P;j<(i+1)*a.P;j++){p+=z[j];s+=u[j];r[j]+=(local[k]*k)*w[j];}
          double t=local[k]*wt[min(i,2*G-i)];val+=t*p;lap+=(.5*t*d*k*(k-1))*s;
        }
      }
      int K=kh[2*k],H=kh[2*k+1];
      if(K>=0){
        a.backward(K,z.data(),a.u.data());
        for(int j=0;j<(K+1)*(K+1);j++){V t=a.u[j];a.u[j]*=sp[k*nm+j];val+=a.u[j]*t;}
        a.forward(K,a.u.data(),q.data());
        a.backward(H,w.data(),a.u.data());
        for(int j=0;j<(H+1)*(H+1);j++){V t=a.u[j];lap+=(hh[k*nm+j]*k*k)*t*t;}
        for(int i=0;i<a.D;i++){
          V s={};for(int j=i*a.P;j<(i+1)*a.P;j++){s+=u[j]*q[j];r[j]+=(2.*k)*q[j]*w[j];}
          lap+=(wt[min(i,2*G-i)]*d*k*(k-1))*s;
        }
      }
      u.swap(w);w.swap(z);
    }
    a.backward(L,r.data(),a.u.data());
    for(int j=0;j<n;j++){
      V t=f[j]*a.u[j];for(int i=0;i<b;i++)grad[(row+i)*stride+j]+=t[i];
    }
    for(int i=0;i<b;i++){out[2*(row+i)]+=val[i];out[2*(row+i)+1]+=lap[i];}
  }
}
