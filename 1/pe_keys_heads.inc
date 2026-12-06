// Included after fused.cpp and pe_pool.hpp. No packing or heap scratch per head.
#include <vector>

namespace pe_kh {
constexpr int tile_keys = 64;

// Four independent keys, accumulating along D in FP64. For two queries the
// converted K vectors feed both rows. Repeat the last real address in a tail;
// its extra lanes are masked before the maximum and never read fictitious V.
template<int R>
static inline void dots4(const float* q, const float* k, int count, Vec (&out)[R]) {
    const float* key[4];
    for (int j=0; j<4; ++j) key[j] = k + 64*std::min(j,count-1);
    Vec a[R][4] = {};
    for (int d=0; d<64; d+=4) {
        Vec query[R];
        for (int r=0; r<R; ++r) query[r] = _mm256_cvtps_pd(_mm_loadu_ps(q+64*r+d));
        for (int j=0; j<4; ++j) {
            Vec x = _mm256_cvtps_pd(_mm_loadu_ps(key[j]+d));
            for (int r=0; r<R; ++r) a[r][j] = _mm256_fmadd_pd(query[r],x,a[r][j]);
        }
    }
    for (int r=0; r<R; ++r) {
        Vec ab = _mm256_hadd_pd(a[r][0],a[r][1]);
        Vec cd = _mm256_hadd_pd(a[r][2],a[r][3]);
        out[r] = _mm256_permute2f128_pd(ab,cd,0x20) + _mm256_permute2f128_pd(ab,cd,0x31);
    }
}

static inline unsigned allowed4(const uint8_t* m, ptrdiff_t stride, int j, int visible) {
    int n = std::clamp(visible-j,0,4);
    unsigned bits = (1u<<n)-1;
    if (!m || !bits) return bits;
    if (!stride) return *m ? bits : 0;
    bits = 0;
    for (int t=0; t<n; ++t) bits |= unsigned(m[ptrdiff_t(j+t)*stride] != 0)<<t;
    return bits;
}

// Fixed K removes short-loop overhead in the 4x8 and 16x16 head batches.
// Online tiles rescale the previous numerator and denominator at the new max;
// tiny heads start and finish in one tile and need no such correction.
template<int R, int FixedK, bool Online>
static void tile(Row (&rows)[R], const float* q, const float* k, const float* v,
                 const uint8_t* mask, ptrdiff_t rs, ptrdiff_t ks,
                 int n, int visible0, int visible1, double scale) {
    if constexpr (FixedK) n = FixedK;
    const int visible[2] = {visible0,visible1};
    const bool full = !mask && visible0 == n && (R == 1 || visible1 == n);
    alignas(32) double weights[R][FixedK ? FixedK : tile_keys];
    Vec maxima[R];
    for (int r=0; r<R; ++r) maxima[r] = splat(Online ? rows[r].maximum : neg_inf);
    for (int j=0; j<n; j+=4) {
        int count = std::min(n-j,4);
        unsigned bits[R];
        unsigned any = 0;
        for (int r=0; r<R; ++r) {
            bits[r] = full ? (1u<<count)-1 : allowed4(mask ? mask+r*rs : nullptr,ks,j,visible[r]);
            any |= bits[r];
        }
        Vec dots[R];
        if (any) dots4(q,k+j*64,count,dots);
        for (int r=0; r<R; ++r) {
            Vec x = !bits[r] ? splat(neg_inf) : bits[r]==15 ? dots[r]*splat(scale)
                                                             : masked_score(dots[r],bits[r],scale);
            _mm256_store_pd(weights[r]+j,x);
            maxima[r] = _mm256_max_pd(maxima[r],x);
        }
    }
    double correction[R];
    for (int r=0; r<R; ++r) {
        Vec x = _mm256_max_pd(maxima[r],_mm256_permute2f128_pd(maxima[r],maxima[r],1));
        double next = _mm256_max_pd(x,_mm256_permute_pd(x,5))[0];
        // No visible keys so far: subtract zero instead of -inf from -inf.
        double center = next == neg_inf ? 0.0 : next;
        correction[r] = !Online || next == rows[r].maximum ? 1.0 : std::exp(rows[r].maximum-next);
        Vec sum = splat(0);
        for (int j=0; j<n; j+=4) {
            Vec w = exp_weight(_mm256_load_pd(weights[r]+j)-splat(center));
            _mm256_store_pd(weights[r]+j,w);
            sum += w;
        }
        rows[r].maximum = next;
        rows[r].sum = (Online ? rows[r].sum*correction[r] : 0.0) + ((sum[0]+sum[1])+(sum[2]+sum[3]));
    }
    for (int d=0; d<64; d+=16) {
        Vec acc[R][4];
        for (int r=0; r<R; ++r) for (int c=0; c<4; ++c)
            acc[r][c] = Online ? _mm256_load_pd(rows[r].value+d+4*c)*splat(correction[r]) : splat(0);
        for (int j=0; j<n; ++j) {
            Vec w[R];
            for (int r=0; r<R; ++r) w[r] = splat(weights[r][j]);
            for (int c=0; c<4; ++c) {
                Vec val = _mm256_cvtps_pd(_mm_loadu_ps(v+64*j+d+4*c));
                for (int r=0; r<R; ++r) acc[r][c] = _mm256_fmadd_pd(w[r],val,acc[r][c]);
            }
        }
        for (int r=0; r<R; ++r) for (int c=0; c<4; ++c) _mm256_store_pd(rows[r].value+d+4*c,acc[r][c]);
    }
}

template<int R,int K>
static inline void tiny_rows(const float* q,const float* k,const float* v,const uint8_t* mask,
                            ptrdiff_t rs,ptrdiff_t ks,int i,int lk,double scale,bool causal,float* out) {
    Row rows[R];
    tile<R,K,false>(rows,q+64*i,k,v,mask ? mask+i*rs : nullptr,rs,ks,lk,
                    causal ? std::min(i+1,lk) : lk,causal ? std::min(i+2,lk) : lk,scale);
    for (int r=0; r<R; ++r) store_normalized_row(rows[r],out+64*(i+r));
}

template<int K>
static void tiny_head(const float* q,const float* k,const float* v,const uint8_t* mask,
                      ptrdiff_t rs,ptrdiff_t ks,int lq,int lk,double scale,bool causal,float* out) {
    int i=0;
    for (; i+1<lq; i+=2) tiny_rows<2,K>(q,k,v,mask,rs,ks,i,lk,scale,causal,out);
    if (i<lq) tiny_rows<1,K>(q,k,v,mask,rs,ks,i,lk,scale,causal,out);
}

// One SIMD lane per query. The four query vectors are the four operands of
// dots4, so each converted key is shared. Normalize all four rows together.
static void head4x8(const float* q,const float* k,const float* v,double scale,float* out) {
    Vec scores[8], maximum = splat(neg_inf);
    for (int j=0; j<8; ++j) {
        Vec dots[1];
        dots4(k+64*j,q,4,dots);
        scores[j] = dots[0]*splat(scale);
        maximum = _mm256_max_pd(maximum,scores[j]);
    }
    alignas(32) double weights[8][4];
    Vec sum = splat(0);
    for (int j=0; j<8; ++j) {
        Vec w = exp_weight(scores[j]-maximum);
        _mm256_store_pd(weights[j],w);
        sum += w;
    }
    for (int d=0; d<64; d+=8) {
        Vec acc[4][2] = {};
        for (int j=0; j<8; ++j) {
            Vec lo = _mm256_cvtps_pd(_mm_loadu_ps(v+64*j+d));
            Vec hi = _mm256_cvtps_pd(_mm_loadu_ps(v+64*j+d+4));
            for (int r=0; r<4; ++r) {
                Vec w = splat(weights[j][r]);
                acc[r][0] = _mm256_fmadd_pd(w,lo,acc[r][0]);
                acc[r][1] = _mm256_fmadd_pd(w,hi,acc[r][1]);
            }
        }
        for (int r=0; r<4; ++r) {
            Vec denom = splat(sum[r]);
            _mm_storeu_ps(out+64*r+d,_mm256_cvtpd_ps(acc[r][0]/denom));
            _mm_storeu_ps(out+64*r+d+4,_mm256_cvtpd_ps(acc[r][1]/denom));
        }
    }
}

// Transpose four independent heads into FP64 lanes for the dot products,
// softmax and weighted sums, then transpose back into head-major output.
static inline void load_across_heads(const float* p, int stride, Vec (&values)[4]) {
    __m128 a = _mm_loadu_ps(p), b = _mm_loadu_ps(p+stride);
    __m128 c = _mm_loadu_ps(p+2*stride), d = _mm_loadu_ps(p+3*stride);
    _MM_TRANSPOSE4_PS(a,b,c,d);
    values[0] = _mm256_cvtps_pd(a); values[1] = _mm256_cvtps_pd(b);
    values[2] = _mm256_cvtps_pd(c); values[3] = _mm256_cvtps_pd(d);
}

static bool four_heads4x8(const float* q, const float* k, const float* v, double scale, float* out) {
    if (!(pe_in_range(q,4*4*64) && pe_in_range(k,4*8*64) && pe_in_range(v,4*8*64))) return false;
    Vec queries[4][64];
    for (int r=0; r<4; ++r) for (int d=0; d<64; d+=4) {
        Vec x[4];
        load_across_heads(q+r*64+d,4*64,x);
        for (int t=0; t<4; ++t) queries[r][d+t]=x[t];
    }
    Vec w[4][8];
    for (int j=0; j<8; ++j) {
        Vec sums[4][4]={};
        for (int d=0; d<64; d+=4) {
            Vec keys[4];
            load_across_heads(k+j*64+d,8*64,keys);
            for (int r=0; r<4; ++r) for (int t=0; t<4; ++t)
                sums[r][t]=_mm256_fmadd_pd(queries[r][d+t],keys[t],sums[r][t]);
        }
        for (int r=0; r<4; ++r)
            w[r][j]=((sums[r][0]+sums[r][1])+(sums[r][2]+sums[r][3]))*splat(scale);
    }
    Vec den[4];
    for (int r=0; r<4; ++r) {
        Vec hi=w[r][0], sum=splat(0);
        for (int j=1; j<8; ++j) hi=_mm256_max_pd(hi,w[r][j]);
        for (int j=0; j<8; ++j) { w[r][j]=exp_weight(w[r][j]-hi); sum+=w[r][j]; }
        den[r]=sum;
    }
    for (int d=0; d<64; d+=4) {
        Vec sums[4][4]={};
        for (int j=0; j<8; ++j) {
            Vec values[4];
            load_across_heads(v+j*64+d,8*64,values);
            for (int r=0; r<4; ++r) for (int t=0; t<4; ++t)
                sums[r][t]=_mm256_fmadd_pd(w[r][j],values[t],sums[r][t]);
        }
        for (int r=0; r<4; ++r) {
            __m128 a=_mm256_cvtpd_ps(sums[r][0]/den[r]), b=_mm256_cvtpd_ps(sums[r][1]/den[r]);
            __m128 c=_mm256_cvtpd_ps(sums[r][2]/den[r]), e=_mm256_cvtpd_ps(sums[r][3]/den[r]);
            _MM_TRANSPOSE4_PS(a,b,c,e);
            float* p=out+r*64+d;
            _mm_storeu_ps(p,a); _mm_storeu_ps(p+256,b); _mm_storeu_ps(p+512,c); _mm_storeu_ps(p+768,e);
        }
    }
    return true;
}

// Use the same K and V loads for the range check and the FP64 arithmetic.
// Even invisible keys participate in the ordered comparison (NaN fails).
static inline __m256 within_bound(__m256 x) {
    return _mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), x),
                         _mm256_set1_ps(10.f), _CMP_LE_OQ);
}

static bool checked_tile(Row& row, const Vec* query, const float* k, const float* v,
                         const uint8_t* mask, ptrdiff_t ks, int n, double scale) {
    alignas(32) double weights[tile_keys];
    Vec maximum = splat(row.maximum);
    auto valid = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
    for (int j=0; j<n; j+=4) {
        const int count = std::min(4, n-j);
        Vec dot[4] = {};
        for (int lane=0; lane<4; ++lane) {
            const float* key = k + 64*(j+std::min(lane,count-1));
            Vec lo = splat(0), hi = splat(0);
            for (int d=0; d<64; d+=8) {
                auto x = _mm256_loadu_ps(key+d);
                valid = _mm256_and_ps(valid, within_bound(x));
                lo = _mm256_fmadd_pd(query[d/4], _mm256_cvtps_pd(_mm256_castps256_ps128(x)), lo);
                hi = _mm256_fmadd_pd(query[d/4+1], _mm256_cvtps_pd(_mm256_extractf128_ps(x,1)), hi);
            }
            dot[lane] = lo + hi;
        }
        Vec ab = _mm256_hadd_pd(dot[0], dot[1]), cd = _mm256_hadd_pd(dot[2], dot[3]);
        Vec scores = _mm256_permute2f128_pd(ab,cd,0x20) + _mm256_permute2f128_pd(ab,cd,0x31);
        unsigned bits = allowed4(mask,ks,j,n);
        Vec x = bits == 15 ? scores*splat(scale) : masked_score(scores,bits,scale);
        _mm256_store_pd(weights+j,x);
        maximum = _mm256_max_pd(maximum,x);
    }
    if (_mm256_movemask_ps(valid) != 255) return false;
    maximum = _mm256_max_pd(maximum,_mm256_permute2f128_pd(maximum,maximum,1));
    double next = _mm256_max_pd(maximum,_mm256_permute_pd(maximum,5))[0];
    Vec center = splat(next == neg_inf ? 0.0 : next);
    double correction = next == row.maximum ? 1.0 : std::exp(row.maximum-next);
    Vec sum = splat(0);
    for (int j=0; j<n; j+=4) {
        Vec w = exp_weight(_mm256_load_pd(weights+j)-center);
        _mm256_store_pd(weights+j,w);
        sum += w;
    }
    row.maximum = next;
    row.sum = row.sum*correction + ((sum[0]+sum[1])+(sum[2]+sum[3]));
    for (int d=0; d<64; d+=16) {
        Vec acc[4];
        for (int c=0; c<4; ++c) acc[c] = _mm256_load_pd(row.value+d+4*c)*splat(correction);
        for (int j=0; j<n; ++j) {
            Vec w = splat(weights[j]);
            for (int c=0; c<2; ++c) {
                auto x = _mm256_loadu_ps(v+j*64+d+8*c);
                valid = _mm256_and_ps(valid,within_bound(x));
                acc[2*c] = _mm256_fmadd_pd(w,_mm256_cvtps_pd(_mm256_castps256_ps128(x)),acc[2*c]);
                acc[2*c+1] = _mm256_fmadd_pd(w,_mm256_cvtps_pd(_mm256_extractf128_ps(x,1)),acc[2*c+1]);
            }
        }
        for (int c=0; c<4; ++c) _mm256_store_pd(row.value+d+4*c,acc[c]);
    }
    return _mm256_movemask_ps(valid) == 255;
}

static int single_query(const float* q,const float* k,const float* v,const uint8_t* mask,
                        ptrdiff_t ks,int lk,double scale,bool causal,float* out) {
    if (causal || lk==1) {
        // Only V[0] is visible. The bulk validation already uses a single dispatch.
        int rc = pe_validate(q,64,k,v,int64_t(lk)*64);
        if (rc != 1) return rc;
        if (!mask || *mask) std::copy_n(v,64,out);
        else std::fill_n(out,64,0.0f);
        return 1;
    }
    if (!pe_in_range(q,64)) return 0;
    Vec query[16];
    for (int d=0; d<64; d+=4) query[d/4] = _mm256_cvtps_pd(_mm_loadu_ps(q+d));
    int units = 1+(lk-1)/tile_keys;
    auto range = [&](int begin,int end,int step,Row& partial) {
        Row local[1];
        for (ptrdiff_t u=begin; u<end; u+=step) {
            ptrdiff_t j=u*tile_keys;
            int n=std::min(tile_keys,lk-int(j));
            if (!checked_tile(local[0],query,k+64*j,v+64*j,mask ? mask+j*ks : nullptr,ks,n,scale))
                return false;
        }
        partial = local[0];
        return true;
    };
    Row result;
    if (units<=4) {
        if (!range(0,units,1,result)) return 0;
    } else {
        auto& pool = pe::pool();
        auto slices = pool.boundaries(units);
        std::vector<Row> partials(slices.size());
        std::atomic<bool> valid{true};
        pool.run([&](int w) {
            auto s = slices[w];
            if (!range(s.begin,s.end,s.step,partials[w])) valid.store(false,std::memory_order_relaxed);
        });
        if (!valid.load(std::memory_order_relaxed)) return 0;
        for (const Row& p : partials) result.maximum = std::max(result.maximum,p.maximum);
        for (const Row& p : partials) if (p.sum != 0) {
            double factor = std::exp(p.maximum-result.maximum);
            result.sum += p.sum*factor;
            for (int d=0; d<64; d+=4) {
                Vec a = _mm256_load_pd(result.value+d);
                _mm256_store_pd(result.value+d,_mm256_fmadd_pd(splat(factor),_mm256_load_pd(p.value+d),a));
            }
        }
    }
    store_normalized_row(result,out);
    return 1;
}
} // namespace pe_kh

extern "C" __declspec(dllexport) int pe_single_query_checked(const float* q,const float* k,
        const float* v,const uint8_t* mask,ptrdiff_t ks,int lk,double scale,int causal,float* out) noexcept {
    try {
        if (!q || !k || !v || !out || lk<=0 || !std::isfinite(scale)) return 0;
        return pe_kh::single_query(q,k,v,mask,ks,lk,scale,causal,out);
    } catch (...) { return -1; }
}

extern "C" __declspec(dllexport) int pe_keys_heads(const float* q,const float* k,const float* v,
        const uint8_t* mask,ptrdiff_t bs,ptrdiff_t hs,ptrdiff_t rs,ptrdiff_t ks,
        int batch,int heads,int lq,int lk,double scale,int causal,float* out) noexcept {
    try {
        if (!q || !k || !v || !out || batch<=0 || heads<=0 || lq<=0 || lk<=0 || !std::isfinite(scale)) return 0;
        if (batch==1 && heads==1) {
            if (lq!=1) return 0;
            return pe_kh::single_query(q,k,v,mask,ks,lk,scale,causal,out);
        } else {
            if (lq>32 || lk>pe_kh::tile_keys || batch>std::numeric_limits<int>::max()/heads) return 0;
            const int count = batch*heads;
            const bool dense4x8 = lq==4 && lk==8 && !mask && !causal &&
                                  _MM_GET_ROUNDING_MODE()==_MM_ROUND_NEAREST;
            if (dense4x8 && (count<=1024 || count>=25600)) {
                int first_single = 0;
                if (count>=25600) {
                    int groups = count/4;
                    auto& pool = pe::pool();
                    auto slices = pool.boundaries(groups);
                    std::atomic<bool> valid{true};
                    pool.run([&](int w) {
                        auto s = slices[w];
                        for (ptrdiff_t g=s.begin; g<s.end; g+=s.step) {
                            ptrdiff_t qi=g*4*4*64, ki=g*4*8*64;
                            if (!pe_kh::four_heads4x8(q+qi,k+ki,v+ki,scale,out+qi)) {
                                valid.store(false,std::memory_order_relaxed);
                                break;
                            }
                        }
                    });
                    if (!valid.load(std::memory_order_relaxed)) return 0;
                    first_single = groups*4;
                }
                // Small batches and the remaining 0–3 heads require no pool wakeup.
                for (int id=first_single; id<count; ++id) {
                    auto qi = ptrdiff_t(id)*4*64, ki = ptrdiff_t(id)*8*64;
                    if (!(pe_in_range(q+qi,4*64) && pe_in_range(k+ki,8*64) && pe_in_range(v+ki,8*64))) return 0;
                    pe_kh::head4x8(q+qi,k+ki,v+ki,scale,out+qi);
                }
                return 1;
            }
            auto& pool = pe::pool();
            auto slices = pool.boundaries(count);
            std::atomic<bool> valid{true};
            pool.run([&](int w) {
                auto s = slices[w];
                for (ptrdiff_t id=s.begin; id<s.end; id+=s.step) {
                    const uint8_t* m = mask ? mask+(id/heads)*bs+(id%heads)*hs : nullptr;
                    ptrdiff_t qi=id*lq*64, ki=id*lk*64;
                    if (!(pe_in_range(q+qi, lq*64) && pe_in_range(k+ki, lk*64) && pe_in_range(v+ki, lk*64))) {
                        valid.store(false, std::memory_order_relaxed);
                        continue;
                    }
                    auto kernel = lk==8 ? pe_kh::tiny_head<8> : lk==16 ? pe_kh::tiny_head<16> : pe_kh::tiny_head<0>;
                    kernel(q+qi,k+ki,v+ki,m,rs,ks,lq,lk,scale,causal,out+qi);
                }
            });
            if (!valid.load(std::memory_order_relaxed)) return 0;
        }
        return 1;
    } catch (...) { return -1; }
}
