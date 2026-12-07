#pragma once
// Packed K is [ceil(N/8),D,8]. Each loaded key vector feeds all four queries.
// Peeling the final odd feature does not change the lane-to-key mapping.
namespace dynamic4 {
using I=int64_t;
inline void dot8(const double* q,I d,const double* keys,Vec (&s)[4][2]) {
    Vec odd[4];
    for(int h=0;h<4;++h){s[h][0]=s[h][1]=odd[h]=_mm256_setzero_pd();}
    I t=0;
    for(;t+1<d;t+=2){
        Vec l=_mm256_loadu_pd(keys+8*t),r=_mm256_loadu_pd(keys+8*t+4);
        #pragma GCC unroll 4
        for(int h=0;h<4;++h){Vec a=splat(q[h*d+t]);s[h][0]=_mm256_fmadd_pd(a,l,s[h][0]);s[h][1]=_mm256_fmadd_pd(a,r,s[h][1]);}
        l=_mm256_loadu_pd(keys+8*t+8);r=_mm256_loadu_pd(keys+8*t+12);
        #pragma GCC unroll 4
        for(int h=0;h<4;++h){Vec a=splat(q[h*d+t+1]);odd[h]=_mm256_fmadd_pd(a,l,odd[h]);s[h][1]=_mm256_fmadd_pd(a,r,s[h][1]);}
    }
    if(t<d){Vec l=_mm256_loadu_pd(keys+8*t),r=_mm256_loadu_pd(keys+8*t+4);
        for(int h=0;h<4;++h){Vec a=splat(q[h*d+t]);s[h][0]=_mm256_fmadd_pd(a,l,s[h][0]);s[h][1]=_mm256_fmadd_pd(a,r,s[h][1]);}}
    for(int h=0;h<4;++h)s[h][0]+=odd[h];
}
// All loads/stores are within logical V rows, including the last 1..7 channels.
inline void values(double* acc,I dv,const double* v,int n,int rows,const double (&w)[4][16],const double* c){
    I t=0;for(;t+8<=dv;t+=8){Vec a[4],b[4];
        for(int h=0;h<4;++h){a[h]=_mm256_loadu_pd(acc+h*dv+t)*splat(c[h]);b[h]=_mm256_loadu_pd(acc+h*dv+t+4)*splat(c[h]);}
        for(int j=0;j<n;++j){Vec lo=_mm256_loadu_pd(v+j*dv+t),hi=_mm256_loadu_pd(v+j*dv+t+4);
            #pragma GCC unroll 4
            for(int h=0;h<4;++h){Vec weight=splat(w[h][j]);a[h]=_mm256_fmadd_pd(weight,lo,a[h]);b[h]=_mm256_fmadd_pd(weight,hi,b[h]);}}
        for(int h=0;h<4;++h){_mm256_storeu_pd(acc+h*dv+t,a[h]);_mm256_storeu_pd(acc+h*dv+t+4,b[h]);}}
    if(t+4<=dv){Vec a[4];
        for(int h=0;h<rows;++h)a[h]=_mm256_loadu_pd(acc+h*dv+t)*splat(c[h]);
        for(int j=0;j<n;++j){Vec x=_mm256_loadu_pd(v+j*dv+t);
            for(int h=0;h<rows;++h)a[h]=_mm256_fmadd_pd(splat(w[h][j]),x,a[h]);}
        for(int h=0;h<rows;++h)_mm256_storeu_pd(acc+h*dv+t,a[h]);
        t+=4;
    }
    for(;t<dv;++t)for(int h=0;h<rows;++h){double x=acc[h*dv+t]*c[h];for(int j=0;j<n;++j)x=std::fma(w[h][j],v[j*dv+t],x);acc[h*dv+t]=x;}
}
template<class Bias> void tile(const double* q,const double* k,const double* v,float* out,I i,I m,I n,I d,I dv,double scale,int kind,bool causal,const Bias& bias,double* acc){
    int rows=int(std::min<I>(4,m-i));I end=causal?std::min(n,i+rows):n;
    double mx[4]={neg_inf,neg_inf,neg_inf,neg_inf},z[4]={};std::fill_n(acc,4*dv,0.);
    for(I j=0;j<end;j+=16){int count=int(std::min<I>(16,end-j));alignas(32) double w[4][16]={};double c[4]={};
        // An entirely -inf block leaves (max, denominator, numerator) unchanged.
        if(kind!=0 && kind!=1 && bias.all_neg_inf(i,rows,j,count))continue;
        for(int off=0;off<count;off+=8){Vec s[4][2];dot8(q+i*d,d,k+(j+off)*d,s);
            for(int h=0;h<rows;++h){_mm256_store_pd(w[h]+off,s[h][0]);_mm256_store_pd(w[h]+off+4,s[h][1]);}}
        for(int h=0;h<rows;++h){I live=causal?std::clamp<I>(i+h+1-j,0,count):count;
            c[h]=sdpa_general_detail::weights(w[h],live,16,i+h,j,scale,kind,bias,mx[h],z[h]);}
        values(acc,dv,v+j*dv,count,rows,w,c);
    }
    for(int h=0;h<rows;++h){double inv=z[h]?1./z[h]:0.;for(I t=0;t<dv;++t)out[(i+h)*dv+t]=float(acc[h*dv+t]*inv);}
}
} // namespace dynamic4
