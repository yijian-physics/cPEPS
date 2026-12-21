#include "wide.cpp"
extern "C" void multi(int B,int stride,int L,int G,int rows,double c,double dd,const double* pol,const double* wt,const double* ff,const double* x,double* val,double* grad,double* lap){
 Grid a(G,L,pol,wt);const int n=(L+1)*(L+1),np=a.P*a.D;
 vector<V> y(np),du(np);
 for(int row=0;row<B;row+=8){
   for(int j=0;j<n;j++){
     V t={};for(int i=0;i<8;i++)t[i]=x[(row+i)*stride+j];
     a.u[j]=ff[j]*t;
   }
   a.forward(L,a.u.data(),y.data());
   for(int d=4;d<=2*rows;d+=2){
     V vv={},ll={};
     for(int k=0;k<a.D;k++){
       V v={},l={};
       for(int j=k*a.P;j<(k+1)*a.P;j++){
         V r=y[j],s=V{}+1.,q=r;
         for(int m=2;m<d;m++){V t=r*q-((m-1)*c)*s;s=q;q=t;}
         v+=r*q-((d-1)*c)*s;l+=s;du[j]=double(d)*q;
       }
       double w=wt[min(k,2*G-k)];
       vv+=w*v;ll+=(w*.5*dd*d*(d-1))*l;
     }
     a.backward(L,du.data(),a.u.data());
     for(int j=0;j<n;j++){
       V t=ff[j]*a.u[j];for(int i=0;i<8;i++)grad[((d/2-2)*B+row+i)*n+j]=t[i];
     }
     for(int i=0;i<8;i++){val[(d/2-2)*B+row+i]=vv[i];lap[(d/2-2)*B+row+i]=ll[i];}
   }
 }
}
