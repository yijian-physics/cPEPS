// Exact likelihood ratio for a uniform mixture of seams on one twisted loop.
// For a shift u (a multiple of the proposal stride), wrap with the seam twist
// and use the rotated endpoint as the target in the new sequence of bridges.
#include <cmath>
extern "C" void mix(int N,int B,int n,int S,const double*x,const double*y,const double*f,const double*g,const double*a,const double*b,const double*c,const double*d,const double*quad,double*out){
    long m=long(B)*n;
    for (int u=0;u<N;u+=N/S){
        double *v=out+u/(N/S)*B;
        for(int h=0;h<B;h++){
            const double *X=x+u*m+h*n;
            const double *Y=y+u*m+h*n;
            double t=0.;
            for(int j=0;j<n;j++)t+=X[j]*X[j]*quad[h*n+j];
            v[h]=t;
        }
        for(int r=0;r<N-1;r++){
            int l=u+r,i=l<N ? l:l-N;
            const double *P=(l<N?x:y)+i*m,*Q=(l+1==N?y:P+m),*G=(l<N?f:g)+i*m;
            for(int h=0;h<B;h++){
                const double *X=P+h*n,*Z=Q+h*n,*Y=y+u*m+h*n,*F=G+h*n;
                double t=0.;
                for(int j=0;j<n;j++){
                    int k=r*n+j;
                    t+= F[j]*(c[k]*(Z[j]-a[k]*X[j]-b[k]*Y[j])-d[k]*F[j]);
                }
                v[h]+=t;
            }
        }
    }
}
