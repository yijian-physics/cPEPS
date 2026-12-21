#include "layers.cpp"
extern "C" void angular(int B,int nf,int nt,int nc,const int* tab,const int* ptr,const int* col,const double* val,
 const double* X,const double* Y,const double* a,double* P,double* D){
    vector<V> f(nt),g(nt);
    double inv[20],sq[20];
    for(int j=0;j<20;j++){sq[j]=sqrt(double(j));inv[j]=1./sqrt(double(j+1));}
    for(int r=0;r<B;r+=8){
        int b=min(B-r,8);
        f[0]=V{}+1.;g[0]=V{};
        for(int k=1;k<nt;k++){
            int i=tab[4*k],t=tab[4*k+1],v=tab[4*k+2],n=tab[4*k+3]-1;
            V x={},y={};for(int j=0;j<b;j++){x[j]=X[(r+j)*nf+i];y[j]=Y[(r+j)*nf+i];}
            f[k]=(x*f[t]-sq[n]*f[v])*inv[n];
            g[k]=(y*f[t]+x*g[t]-sq[n]*(g[v]+a[i]*f[v]))*inv[n];
        }
        for(int k=0;k<nc;k++){
            V p={},q={};
            for(int j=ptr[k];j<ptr[k+1];j++){p+=val[j]*f[col[j]];q+=val[j]*g[col[j]];}
            for(int j=0;j<b;j++){P[(j+r)*nc+k]=p[j];D[(j+r)*nc+k]=q[j];}
        }
    }
}
extern "C" void local(int B,int nf,int L,int G,int K,int deg,double c,double d,const double* pol,const double* wt,const double* f,const double* X,const double* Y,double* O){
  Grid a(G,max(K,L),pol,wt);
  int np=a.P*a.D,n=(L+1)*(L+1),nc=(K+1)*(K+1);
  vector<V> y(np),u(np),p(np),q(np),w(np),tmp(np);
  for(int row=0;row<B;row+=8){
    int b=min(8,B-row);
    for(int i=0;i<2;i++){
        auto x=i?Y:X;
        for(int j=0;j<n;j++){
          V t={};for(int l=0;l<b;l++)t[l]=x[(row+l)*nf+j];
          a.u[j]=t*f[j];
        }
        a.forward(L,a.u.data(),i?u.data():y.data());
    }
    for(int j=0;j<np;j++){p[j]=V{}+1.;q[j]=y[j];}
    for(int k=2;k<=deg;k++){
        for(int j=0;j<np;j++){
            w[j]=y[j]*q[j]-(c*(k-1))*p[j];
            tmp[j]=double(k)*u[j]*q[j]-(.5*d*k*(k-1))*p[j];
        }
        for(int i=0;i<2;i++){
            a.backward(K,i?tmp.data():w.data(),a.u.data());
            for(int j=0;j<nc;j++)for(int l=0;l<b;l++)O[(((row+l)*(deg-1)+k-2)*2+i)*nc+j]=a.u[j][l];
        }
        p.swap(q);q.swap(w);
    }
  }
}
