#pragma once
// Same translation-unit prerequisites and packed [ceil(N/8),D,8] K as dynamic4.
#include "dynamic4.hpp"

namespace r5_dynamic {
using I = int64_t;
constexpr int block = 32;

// Win64 only guarantees 16-byte call-stack alignment. MinGW GCC can use
// vmovapd to pass a by-value Vec to out-of-line exp_weight on that stack.
// Flatten this one call boundary, retaining the shared exp approximation.
__attribute__((always_inline,flatten)) inline Vec soft_exp(Vec x) { return exp_weight(x); }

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

// One real row/key pair in the packed panel. Match dot8's split reduction
// for lanes 0..3 and its serial reduction for lanes 4..7, even on odd D.
inline double dot1(const double* q, I d, const double* k, int lane) {
    double a=0., odd=0.;
    if (lane<4) {
        I t=0;
        for (; t+1<d; t+=2) {
            a=std::fma(q[t],k[8*t+lane],a);
            odd=std::fma(q[t+1],k[8*(t+1)+lane],odd);
        }
        if (t<d) a=std::fma(q[t],k[8*t+lane],a);
        return a+odd;
    }
    for (I t=0; t<d; ++t) a=std::fma(q[t],k[8*t+lane],a);
    return a;
}

// w holds decoded additive bias on entry (only live slots are needed).
// Define the entire eight-slot score group: softmax later loads four at once.
template<bool Add>
inline void selected(const double* q, I d, const double* k, unsigned bits,
                     double scale, double* w, Vec& peak) {
    double p=neg_inf;
    for (int l=0; l<8; ++l) {
        double x=neg_inf;
        if (bits & (1u<<l)) {
            x=dot1(q,d,k,l)*scale;
            if constexpr (Add) x+=w[l];
            p=std::max(p,x);
        }
        w[l]=x;
    }
    peak=_mm256_max_pd(peak,splat(p));
}

// No additive work is instantiated in the dense/bool full-panel loop.
// Mixed additive panels: a row with at most two finite lanes uses scalar
// dots; otherwise use the vector kernel. When no row is sparse, K still
// feeds all R rows together. The threshold is a work cap, not a bias cutoff.
template<int R>
inline void additive8(const double* q,I d,const double* k,double scale,int b,
                      const uint32_t (&live)[R],double (&w)[R][block],Vec (&peak)[R]) {
    unsigned bits[R];
    bool sparse=false;
    for (int h=0; h<R; ++h) {
        bits[h]=(live[h]>>b)&255u;
        sparse |= __builtin_popcount(bits[h])<=2;
    }
    auto store=[&](int h,Vec lo,Vec hi) {
        double* dst=w[h]+b;
        Vec x=lo*splat(scale)+_mm256_load_pd(dst);
        Vec y=hi*splat(scale)+_mm256_load_pd(dst+4);
        peak[h]=_mm256_max_pd(peak[h],_mm256_max_pd(x,y));
        _mm256_store_pd(dst,x); _mm256_store_pd(dst+4,y);
    };
    if (!sparse) {
        Vec lo[R],hi[R]; dot8(q,d,k,lo,hi);
        for (int h=0; h<R; ++h) store(h,lo[h],hi[h]);
    } else for (int h=0; h<R; ++h) {
        const double* row=d ? q+h*d : q;
        if (__builtin_popcount(bits[h])<=2) selected<true>(row,d,k,bits[h],scale,w[h]+b,peak[h]);
        else { Vec lo[1],hi[1]; dot8(row,d,k,lo,hi); store(h,lo[0],hi[0]); }
    }
}

template<int R, int Mask, class Bias>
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
        alignas(32) double w[R][block];
        uint32_t live[R]{}, active=0;
        // Preserve the cheap prepared-mask -inf block test, including when
        // only the last (empty) block remains to flush an earlier numerator.
        bool empty=false;
        if constexpr (Mask==2) {
            empty=bias.all_neg_inf(i,R,j,std::min(count,16)) &&
                  (count<=16 || bias.all_neg_inf(i,R,j+16,count-16));
        }
        if (!empty) for (int h=0; h<R; ++h) {
            int l=causal ? int(std::clamp<I>(i+h+1-j,0,count)) : count;
            if constexpr (Mask==2) {
                for (int b=0; b<l; ++b) {
                    w[h][b]=bias(i+h,j+b);
                    if (w[h][b]!=neg_inf) live[h]|=uint32_t(1)<<b;
                }
                std::fill(w[h]+l,w[h]+count,neg_inf);
            } else if constexpr (Mask==1) {
                live[h]=0;
                for (int b=0; b<l; ++b) if (bias(i+h,j+b)!=neg_inf) live[h]|=uint32_t(1)<<b;
            } else live[h]=prefix(l);
            active|=live[h];
        }
        if (!active && !last) continue;
        Vec peak[R];
        for (int h=0; h<R; ++h) peak[h]=splat(mx[h]);
        {R4_TIMER(3);
        const int full=count&~7;
        for (int b=0; b<full; b+=8) {
            if (!((active>>b)&255u)) continue;
            if constexpr (Mask==2) {
                additive8(q,d,d ? k+(j+b)*d : k,scale,b,live,w,peak);
                continue;
            }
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
        // full can be 32: guard before shifting a uint32_t by full.
        if (full<count && (active>>full)) {
            for (int h=0; h<R; ++h)
                selected<Mask==2>(d ? q+h*d : q,d,d ? k+(j+full)*d : k,
                                  live[h]>>full,scale,w[h]+full,peak[h]);
        }
        }
        double c[R],inv[R]{};
        {R4_TIMER(4);for (int h=0; h<R; ++h) {
            Vec p=_mm256_max_pd(peak[h],_mm256_permute2f128_pd(peak[h],peak[h],1));
            double next=_mm256_max_pd(p,_mm256_permute_pd(p,5))[0];
            c[h]=next==mx[h] ? 1. : mx[h]==neg_inf ? 0. : soft_exp(splat(mx[h]-next))[0];
            mx[h]=next;
            Vec total=splat(0.);
            for (int b=0; b<count; b+=4) {
                if (!((active>>b)&15u)) continue; // PV won't visit these keys
                Vec a=((live[h]>>b)&15u) ? soft_exp(_mm256_load_pd(w[h]+b)-splat(next)) : splat(0.);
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
    auto rows=[&]<int R>() {
        if (kind!=0 && kind!=1) {
            R4_TIMER(9);
            run<R,2>(q,k,v,out,i,n,d,dv,scale,causal,bias,acc);
        } else if (kind==1) run<R,1>(q,k,v,out,i,n,d,dv,scale,causal,bias,acc);
        else run<R,0>(q,k,v,out,i,n,d,dv,scale,causal,bias,acc);
    };
    switch (m-i) {
        case 1: rows.template operator()<1>(); break;
        case 2: rows.template operator()<2>(); break;
        case 3: rows.template operator()<3>(); break;
        default: rows.template operator()<4>();
    }
}
} // namespace r5_dynamic
