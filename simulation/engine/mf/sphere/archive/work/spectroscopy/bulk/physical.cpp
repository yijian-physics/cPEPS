// Gauss-Legendre x Fourier transform over real spherical harmonics.
// Harmonic index = ell^2 + k with k=0,2m-1 (cos),2m (sin).
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
using V=double __attribute__((vector_size(64)));
using std::vector;
struct Sphere {
    int L,N,W,n;
    double r,a,c;
    vector<double> w,z,trig;
    // Each quadrature longitude is taken halfway between grid points, at
    // (j+1/2)*pi/(2L+2). Sum the four longitudes {t,-t,pi+t,pi-t} together.
    // For the scalar quartic, the individual samples are E +- H +- O +- Q,
    // with signs of H, O and Q multiplying to +1. No Fourier padding.
    template<int fixedL,bool coeff,bool reverse,bool full>
    void direct(const double* phi, double* out, int nr, double* grad){
        const int lmax=fixedL>0 ? fixedL : L;
        const int d=lmax+1, wsize=2*lmax+1, nm=d*d;
        const int batch=full?8:nr;
        for (int j=coeff?1:0;j<nm;++j){
            V q={};
            for(int h=0;h<batch;++h) q[h]=phi[h*nm+j];
            s[j]=q;
        }
        if(coeff) s[0]=V{};
        for(int k=0;k<wsize;++k){
            int m=(k+1)/2;
            alignas(64) V even[fixedL>0?fixedL+1:81],odd[fixedL>0?fixedL+1:81];
            for(int i=0;i<d;++i){even[i]=V{}; odd[i]=V{};}
            for(int l=m;l<=lmax;++l) {
                int j=l*l+k;
                V q=s[j];
                const double *p=&z[j*d];
                V *e=((l-m)&1)?odd:even;
                for(int i=0;i<d;++i) e[i]+=p[i]*q;
            }
            for(int i=0;i<lmax;++i){
                t[i*wsize+k]=even[i]+odd[i];
                t[(2*lmax-i)*wsize+k]=even[i]-odd[i];
            }
            t[lmax*wsize+k]=even[lmax];
        }
        V total={},z1={},z2={};
        for(int i=0;i<wsize;++i){
            V* f=t.data()+i*wsize;
            alignas(64) V df[fixedL>0?2*fixedL+1:161];
            if(reverse) for(int k=0;k<wsize;++k) df[k]=V{};
            V e4={},e3={},e2={};
            for(int j=0;j<d;++j){
                const double* g=trig.data()+j*wsize;
                V c0=f[0], s0={}, c1={}, s1={};
                for(int m=1;m<=lmax;m+=2){
                    c1+=g[2*m-1]*f[2*m-1];
                    s1+=g[2*m]*f[2*m];
                    if(m+1<=lmax){
                        c0+=g[2*m+1]*f[2*m+1];
                        s0+=g[2*m+2]*f[2*m+2];
                    }
                }
                V h=c0*c0+s0*s0+c1*c1+s1*s1, u=c0*s0+c1*s1, v=c0*c1+s0*s1, k=c0*s1+s0*c1;
                // Use Fourier power sums of y^2. h,u,v,k are its four characters.
                e2+=h;
                e4+=h*h+4.*(u*u+v*v+k*k);
                if(coeff) e3+=c0*h+2.*(s0*u+c1*v+s1*k);
                if(reverse) {
                    V rr=r+a*h;
                    V d0=rr*c0+2.*a*(s0*u+c1*v+s1*k);
                    V d1=rr*s0+2.*a*(c0*u+s1*v+c1*k);
                    V d2=rr*c1+2.*a*(s1*u+c0*v+s0*k);
                    V d3=rr*s1+2.*a*(c1*u+s0*v+c0*k);
                    df[0]+=d0;
                    for(int m=1;m<=lmax;m+=2){
                        df[2*m-1]+=d2*g[2*m-1];
                        df[2*m  ]+=d3*g[2*m];
                        if(m+1<=lmax){
                            df[2*m+1]+=d0*g[2*m+1];
                            df[2*m+2]+=d1*g[2*m+2];
                        }
                    }
                }
            }
            double wt=w[std::min(i,wsize-1-i)]*(double(N)/d);
            if(reverse) for(int k=0;k<wsize;++k) f[k]=df[k]*wt;
            total+=wt*(.5*r*e2+.25*a*e4);
            if(coeff) { z1+=wt*e3; z2+=wt*e2; }
        }
        if(coeff){
            const double inv=z[0];
            for(int h=0;h<batch;++h){
                out[h*4]=total[h]+c;
                out[h*4+1]=a*inv*z1[h];
                out[h*4+2]=.5*r+1.5*a*inv*inv*z2[h];
                out[h*4+3]=.25*a*inv*inv;
            }
        } else {
            for(int h=0;h<batch;++h) out[h]=total[h]+c;
        }
        if(reverse){
            for(int k=0;k<wsize;++k) {
                int m=(k+1)/2;
                alignas(64) V even[81],odd[81];
                for(int i=0;i<lmax;++i){
                    V u=t[i*wsize+k],v=t[(2*lmax-i)*wsize+k];
                    even[i]=u+v; odd[i]=u-v;
                }
                even[lmax]=t[lmax*wsize+k];odd[lmax]=V{};
                for(int l=m;l<=lmax;++l){
                    int j=l*l+k;
                    V *e=((l-m)&1)?odd:even;
                    const double *p=&z[j*d];
                    V u={},v={};
                    int i=0;
                    for(;i<lmax;i+=2){u+=p[i]*e[i];v+=p[i+1]*e[i+1];}
                    if(i==lmax)u+=p[i]*e[i];
                    V q=u+v;
                    for(int h=0;h<batch;++h) grad[h*nm+j]=q[h];
                }
            }
        }
    }
    template<bool coeff,bool reverse>
    void apply_direct(const double* phi, double* out, int b, double* grad) {
        if (b<8) return direct<0,coeff,reverse,false>(phi,out,b,grad);
        switch(L){
        case 4: return direct<4,coeff,reverse,true>(phi,out,b,grad);
        case 6: return direct<6,coeff,reverse,true>(phi,out,b,grad);
        case 8: return direct<8,coeff,reverse,true>(phi,out,b,grad);
        case 10: return direct<10,coeff,reverse,true>(phi,out,b,grad);
        case 12: return direct<12,coeff,reverse,true>(phi,out,b,grad);
        case 16: return direct<16,coeff,reverse,true>(phi,out,b,grad);
        case 18: return direct<18,coeff,reverse,true>(phi,out,b,grad);
        case 24: return direct<24,coeff,reverse,true>(phi,out,b,grad);
        default: return direct<0,coeff,reverse,true>(phi,out,b,grad);
        }
    }
    vector<V> t,s;
    Sphere(int l,int u,double* polar,double* weight,double rr,double aa,double cc):
       L(l),N(u),W(2*l+1),n((l+1)*(l+1)),r(rr),a(aa),c(cc),
       w(weight,weight+l+1),z(polar,polar+n*(l+1)),t(W*W),s(n) {
        trig.resize((L+1)*W);
        for(int j=0;j<=L;++j){
            double phi=(j+.5)*M_PI/(2*L+2);
            for(int m=1;m<=L;++m){
                trig[j*W+2*m-1]=cos(m*phi);
                trig[j*W+2*m]=sin(m*phi);
            }
        }
    }
};
extern "C" Sphere *sph_init(int l,int u,double *polar,double *w,double r,double a,double c){
    Sphere *p=new Sphere(l,u,polar,w,r,a,c);
    return p;
}
extern "C" void sph_free(Sphere *p){delete p;}
extern "C" void sph_run(Sphere *p,int batch,const double *phi,double *out,double *grad){
    for(int j=0,n=p->n;j<batch;j+=8){
        if(grad) p->apply_direct<false,true>(phi+j*n,out+j,std::min(8,batch-j),grad+j*n);
        else p->apply_direct<false,false>(phi+j*n,out+j,std::min(8,batch-j),nullptr);
    }
}
extern "C" void sph_coeff(Sphere *p,int batch,const double *phi,double *out){
    for(int j=0;j<batch;j+=8)p->apply_direct<true,false>(phi+j*p->n,out+4*j,std::min(8,batch-j),nullptr);
}
