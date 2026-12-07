#pragma once
// Same translation-unit prerequisites and packed [ceil(N/8),D,8] K as dynamic4.
#include "dynamic4.hpp"

namespace r4_dynamic {
using I = int64_t;
constexpr int block = 32;

inline uint32_t prefix(int count) {
    return count == 32 ? UINT32_MAX : (uint32_t(1) << count) - 1;
}

// Preserve the two dot reduction orders of dynamic4; don't load padded Q rows.
template<int R>
inline void dot8(const double* q, I d, const double* k, Vec (&lo)[R], Vec (&hi)[R]) {
    Vec odd[R]{};
    for (int h=0; h<R; ++h) lo[h] = hi[h] = splat(0.);
    I t=0;
    for (; t+1<d; t+=2) {
        Vec l=_mm256_loadu_pd(k+8*t), r=_mm256_loadu_pd(k+8*t+4);
        for (int h=0; h<R; ++h) {
            Vec a=splat(q[h*d+t]);
            lo[h]=_mm256_fmadd_pd(a,l,lo[h]); hi[h]=_mm256_fmadd_pd(a,r,hi[h]);
        }
        l=_mm256_loadu_pd(k+8*t+8); r=_mm256_loadu_pd(k+8*t+12);
        for (int h=0; h<R; ++h) {
            Vec a=splat(q[h*d+t+1]);
            odd[h]=_mm256_fmadd_pd(a,l,odd[h]); hi[h]=_mm256_fmadd_pd(a,r,hi[h]);
        }
    }
    if (t<d) {
        Vec l=_mm256_loadu_pd(k+8*t), r=_mm256_loadu_pd(k+8*t+4);
        for (int h=0; h<R; ++h) {
            Vec a=splat(q[h*d+t]);
            lo[h]=_mm256_fmadd_pd(a,l,lo[h]); hi[h]=_mm256_fmadd_pd(a,r,hi[h]);
        }
    }
    for (int h=0; h<R; ++h) lo[h]+=odd[h];
}

inline Vec visible(Vec x, unsigned bits) {
    auto mask=_mm256_sllv_epi64(_mm256_set1_epi64x(bits),_mm256_setr_epi64x(63,62,61,60));
    return _mm256_blendv_pd(splat(neg_inf),x,_mm256_castsi256_pd(mask));
}

// The first block starts in registers; the last block normalizes straight to
// float output. Scratch is read/written only between nonempty key blocks.
template<int R, int Groups, bool Tail, bool Sparse>
inline void channels(const double (&w)[R][block], const double (&c)[R], const double (&inv)[R],
                     const double* v, I dv, I t, int count, uint32_t active,
                     bool first, bool last, double* acc, float* out) {
    const int lanes=Tail ? int(dv-t) : 4;
    auto mask=_mm256_cmpgt_epi64(_mm256_set1_epi64x(lanes),_mm256_setr_epi64x(0,1,2,3));
    auto load=[&](const double* p) {
        if constexpr (Tail) return _mm256_maskload_pd(p,mask);
        else return _mm256_loadu_pd(p);
    };
    Vec a[R][Groups];
    for (int h=0; h<R; ++h) for (int g=0; g<Groups; ++g)
        a[h][g]=first ? splat(0.) : load(acc+h*dv+t+4*g)*splat(c[h]);
    auto key=[&](int j) {
        Vec x[Groups];
        for (int g=0; g<Groups; ++g) x[g]=load(v+j*dv+t+4*g);
        for (int h=0; h<R; ++h) {
            Vec weight=splat(w[h][j]);
            for (int g=0; g<Groups; ++g) a[h][g]=_mm256_fmadd_pd(weight,x[g],a[h][g]);
        }
    };
    if constexpr (Sparse) {
        for (; active; active &= active-1) key(__builtin_ctz(active));
    } else for (int j=0; j<count; ++j) key(j);
    for (int h=0; h<R; ++h) for (int g=0; g<Groups; ++g) {
        I offset=h*dv+t+4*g;
        if (last) {
            __m128 x=_mm256_cvtpd_ps(a[h][g]*splat(inv[h]));
            if constexpr (Tail) std::memcpy(out+offset,&x,lanes*sizeof(float));
            else _mm_storeu_ps(out+offset,x);
        } else if constexpr (Tail) _mm256_maskstore_pd(acc+offset,mask,a[h][g]);
        else _mm256_storeu_pd(acc+offset,a[h][g]);
    }
}

template<bool Sparse, int R>
inline void values(const double (&w)[R][block], const double (&c)[R], const double (&inv)[R],
                   const double* v, I dv, int count, uint32_t active,
                   bool first, bool last, double* acc, float* out) {
    I t=0;
    for (; t+8<=dv; t+=8) channels<R,2,false,Sparse>(w,c,inv,v,dv,t,count,active,first,last,acc,out);
    if (t+4<=dv) { channels<R,1,false,Sparse>(w,c,inv,v,dv,t,count,active,first,last,acc,out); t+=4; }
    if (t<dv) channels<R,1,true,Sparse>(w,c,inv,v,dv,t,count,active,first,last,acc,out);
}

template<int R, bool BoolMask, class Bias>
void run(const double* q, const double* k, const double* v, float* out, I i, I n, I d, I dv,
         double scale, bool causal, const Bias& bias, double* acc) {
    const I end=causal ? std::min(n,i+R) : n;
    out+=i*dv;
    if (end==0) { std::fill_n(out,R*dv,0.f); return; }
    if (d) q+=i*d;
    double mx[R], sum[R]{};
    std::fill_n(mx,R,neg_inf);
    bool first=true;
    for (I j=0; j<end; j+=block) {
        const int count=int(std::min<I>(block,end-j));
        const bool last=end-j<=block;
        uint32_t live[R], active=0;
        for (int h=0; h<R; ++h) {
            int l=causal ? int(std::clamp<I>(i+h+1-j,0,count)) : count;
            if constexpr (BoolMask) {
                live[h]=0;
                for (int b=0; b<l; ++b) if (bias(i+h,j+b)!=neg_inf) live[h]|=uint32_t(1)<<b;
            } else live[h]=prefix(l);
            active|=live[h];
        }
        if (!active && !last) continue;
        alignas(32) double w[R][block];
        Vec peak[R];
        for (int h=0; h<R; ++h) peak[h]=splat(mx[h]);
        {R4_TIMER(3);for (int b=0; b<count; b+=8) {
            if (!((active>>b)&255u)) continue;
            Vec lo[R],hi[R];
            dot8(q,d,d ? k+(j+b)*d : k,lo,hi);
            for (int h=0; h<R; ++h) {
                unsigned bits=(live[h]>>b)&255u;
                Vec x=lo[h]*splat(scale), y=hi[h]*splat(scale);
                if (bits!=255u) { x=visible(x,bits); y=visible(y,bits>>4); }
                peak[h]=_mm256_max_pd(peak[h],_mm256_max_pd(x,y));
                _mm256_store_pd(w[h]+b,x); _mm256_store_pd(w[h]+b+4,y);
            }
        }
        }
        double c[R],inv[R]{};
        {R4_TIMER(4);for (int h=0; h<R; ++h) {
            Vec p=_mm256_max_pd(peak[h],_mm256_permute2f128_pd(peak[h],peak[h],1));
            double next=_mm256_max_pd(p,_mm256_permute_pd(p,5))[0];
            c[h]=next==mx[h] ? 1. : mx[h]==neg_inf ? 0. : exp_weight(splat(mx[h]-next))[0];
            mx[h]=next;
            Vec total=splat(0.);
            for (int b=0; b<count; b+=4) {
                if (!((active>>b)&15u)) continue; // PV won't visit these keys
                Vec a=((live[h]>>b)&15u) ? exp_weight(_mm256_load_pd(w[h]+b)-splat(next)) : splat(0.);
                _mm256_store_pd(w[h]+b,a);
                total+=a;
            }
            sum[h]=sum[h]*c[h]+sdpa_general_detail::sum4(total);
            if (last && sum[h]) inv[h]=1./sum[h];
        }
        }
        R4_TIMER(5);
        if (active==prefix(count)) values<false>(w,c,inv,v+j*dv,dv,count,active,first,last,acc,out);
        else values<true>(w,c,inv,v+j*dv,dv,count,active,first,last,acc,out);
        first=false;
    }
}

template<class Bias>
void tile(const double* q,const double* k,const double* v,float* out,I i,I m,I n,I d,I dv,
          double scale,int kind,bool causal,const Bias& bias,double* acc) {
    if (i>=m || !dv) return;
    // Additive masks retain R3's exact bias decoding and -inf block pruning.
    if (kind!=0 && kind!=1) {
        R4_TIMER(9);dynamic4::tile(q,k,v,out,i,m,n,d,dv,scale,kind,causal,bias,acc);
        return;
    }
    auto rows=[&]<int R>() {
        if (kind==1) run<R,true>(q,k,v,out,i,n,d,dv,scale,causal,bias,acc);
        else run<R,false>(q,k,v,out,i,n,d,dv,scale,causal,bias,acc);
    };
    switch (m-i) {
        case 1: rows.template operator()<1>(); break;
        case 2: rows.template operator()<2>(); break;
        case 3: rows.template operator()<3>(); break;
        default: rows.template operator()<4>();
    }
}
} // namespace r4_dynamic
