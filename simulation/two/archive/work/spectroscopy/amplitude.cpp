// Integrate all Wick powers sharing a radial filter at once. No gradient work.
#include "layers.cpp"
extern "C" void amplitude_group(int B,int stride,int L,int G,int M,int maxdeg,double c,
   const double* polar,const double* weight,const double* ff,const int* cut,
   const double* local,const double* spectrum,const double* x,double* result){
    Grid a(G,M,polar,weight);
    const int n=(L+1)*(L+1),np=a.P*a.D,nm=a.n;
    vector<V> y(np),prev(np),cur(np);
    for(int row=0;row<B;row+=8){
        int b=min(8,B-row);
        for(int j=0;j<n;j++){
            V t={};for(int i=0;i<b;i++)t[i]=x[(row+i)*stride+j];
            a.u[j]=ff[j]*t;
        }
        a.forward(L,a.u.data(),y.data());
        for(int j=0;j<np;j++){prev[j]=V{}+1.;cur[j]=y[j];}
        V base={},diff={};
        for(int k=2;k<=maxdeg;k++){
            for(int j=0;j<np;j++)prev[j]=y[j]*cur[j]-((k-1)*c)*prev[j];
            prev.swap(cur);
            if(local[2*k]!=0.||local[2*k+1]!=0.){
                V v={};
                for(int i=0;i<a.D;i++){
                    V sum={};for(int j=i*a.P;j<(i+1)*a.P;j++)sum+=cur[j];
                    v+=sum*weight[min(i,2*G-i)];
                }
                base+=v*local[2*k];diff+=v*local[2*k+1];
            }
            const int K=cut[k];
            if(K>=0){
                a.backward(K,cur.data(),a.u.data());
                for(int j=0;j<(K+1)*(K+1);j++){
                    V t=a.u[j]*a.u[j];
                    base+=t*spectrum[(k*nm+j)*2];diff+=t*spectrum[(k*nm+j)*2+1];
                }
            }
        }
        for(int i=0;i<b;i++){result[2*(row+i)]+=base[i];result[2*(row+i)+1]+=diff[i];}
    }
}
