#include "layers.cpp"
// Compute even moments, and when requested, power outside the retained field band of
// a cubic, and of the directional derivative of that cubic. Grid exact through 6L.
extern "C" void moments(int B,int L,int G,const double* polar,const double* weight,
        const double* x,const double* z,double* out) {
 Grid a(G,L,polar,weight);int n=(L+1)*(L+1),np=a.P*a.D;
 vector<V> y(np),r(np),v(np);
 for(int b=0;b<B;b+=8){
   int sz=min(8,B-b);
   auto to_grid=[&](const double* f,V* q){
     for(int j=0;j<n;j++){V t={};for(int i=0;i<sz;i++)t[i]=f[(b+i)*n+j];a.u[j]=t;}
     a.forward(L,a.u.data(),q);
   };
   to_grid(x,y.data());
   if(z)to_grid(z,r.data());
   V h[8]={};
   for(int i=0;i<a.D;i++){
     V g[6]={};
     if(z){
       for(int j=i*a.P;j<(i+1)*a.P;j++){
          V p=y[j]*y[j],q=r[j]*r[j];
          g[0]+=p;g[1]+=p*p;g[2]+=p*p*p;g[3]+=q;g[4]+=q*p;g[5]+=q*p*p;
          v[j]=p*y[j];r[j]*=p;
       }
     }else{
       for(int j=i*a.P;j<(i+1)*a.P;j++){
          V p=y[j]*y[j];g[0]+=p;g[1]+=p*p;g[2]+=p*p*p;
       }
     }
     for(int j=0;j<6;j++)h[j]+=weight[min(i,2*G-i)]*g[j];
   }
   if(z){
      a.backward(L,v.data(),a.u.data());
      h[6]=h[2];for(int j=0;j<n;j++)h[6]-=a.u[j]*a.u[j];
      a.backward(L,r.data(),a.u.data());
      h[7]=h[5];for(int j=0;j<n;j++)h[7]-=a.u[j]*a.u[j];
   }
   for(int i=0;i<sz;i++)for(int j=0;j<8;j++)out[8*(b+i)+j]=h[j][i];
 }
}
