// AVX2/FMA experiment: 8 queries x 32 keys, D = Dv = 64.
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

using Vec = __m256d;
constexpr double neg_inf = -std::numeric_limits<double>::infinity();
static inline Vec splat(double x) { return _mm256_set1_pd(x); }

// exp(x) for nonpositive softmax arguments. Reduce to |r| <= log(2)/2,
// then evaluate exp(r) to degree 12. Weights below exp(-708) are negligible
// even when multiplied by the largest finite float32 value.
static inline Vec exp_weight(Vec x) {
    Vec valid = _mm256_cmp_pd(x, splat(-708), _CMP_GE_OQ);
    x = _mm256_max_pd(x, splat(-708));
    Vec n = _mm256_round_pd(x * splat(1.4426950408889634), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    Vec r = _mm256_fnmadd_pd(n, splat(0.6931471803691238), x);
    r = _mm256_fnmadd_pd(n, splat(1.9082149292705877e-10), r);
    Vec p = splat(1.0 / 479001600);
    constexpr double coeff[] = {1./39916800, 1./3628800, 1./362880, 1./40320, 1./5040,
                                1./720, 1./120, 1./24, 1./6, 0.5, 1, 1};
    for (double c : coeff) p = _mm256_fmadd_pd(p, r, splat(c));
    auto exponent = _mm256_cvtepi32_epi64(_mm256_cvtpd_epi32(n + splat(1023)));
    return _mm256_and_pd(valid, p * _mm256_castsi256_pd(_mm256_slli_epi64(exponent, 52)));
}

struct Row {
    double maximum = neg_inf, sum = 0;
    alignas(32) double value[64] = {};
};

static inline Vec masked_score(Vec score, unsigned bits, double scale) {
    // blendv_pd reads only the sign bit. Move bit g to bit 63 of lane g.
    const auto shifts = _mm256_setr_epi64x(63, 62, 61, 60);
    auto lanes = _mm256_sllv_epi64(_mm256_set1_epi64x(bits), shifts);
    return _mm256_blendv_pd(splat(neg_inf), score * splat(scale), _mm256_castsi256_pd(lanes));
}

static inline void consume(Row& row, Vec score, const float* v, unsigned bits, double scale) {
    if (!bits) return;
    score = masked_score(score, bits, scale);
    Vec pairs = _mm256_max_pd(score, _mm256_permute2f128_pd(score, score, 1));
    double next = std::max(row.maximum, _mm256_max_pd(pairs, _mm256_permute_pd(pairs, 5))[0]);
    Vec w = exp_weight(score - splat(next));
    double correction = next == row.maximum ? 1.0 : exp_weight(splat(row.maximum - next))[0];
    row.maximum = next;
    row.sum = row.sum * correction + ((w[0] + w[1]) + (w[2] + w[3]));
    Vec w0 = _mm256_permute4x64_pd(w, 0x00), w1 = _mm256_permute4x64_pd(w, 0x55);
    Vec w2 = _mm256_permute4x64_pd(w, 0xaa), w3 = _mm256_permute4x64_pd(w, 0xff);
    for (int d = 0; d < 64; d += 4) {
        Vec a = _mm256_load_pd(row.value + d) * splat(correction);
        a = _mm256_fmadd_pd(w0, _mm256_cvtps_pd(_mm_loadu_ps(v + d)), a);
        a = _mm256_fmadd_pd(w1, _mm256_cvtps_pd(_mm_loadu_ps(v + 64 + d)), a);
        a = _mm256_fmadd_pd(w2, _mm256_cvtps_pd(_mm_loadu_ps(v + 128 + d)), a);
        a = _mm256_fmadd_pd(w3, _mm256_cvtps_pd(_mm_loadu_ps(v + 192 + d)), a);
        _mm256_store_pd(row.value + d, a);
    }
}

static inline void accumulate_values16(Row& row, const double* weights, const float* v, double correction) {
    for (int d=0; d<64; d+=16) {
        Vec a[4];
        for (int c=0; c<4; ++c) a[c] = _mm256_load_pd(row.value+d+4*c)*splat(correction);
        for (int key=0; key<16; ++key) {
            Vec w = splat(weights[key]);
            for (int c=0; c<4; ++c) {
                Vec value = _mm256_cvtps_pd(_mm_loadu_ps(v+64*key+d+4*c));
                a[c] = _mm256_fmadd_pd(w, value, a[c]);
            }
        }
        for (int c=0; c<4; ++c) _mm256_store_pd(row.value+d+4*c, a[c]);
    }
}

// Keep four independent channel vectors per row. Each converted V vector
// feeds two FMAs before advancing to the next four channels.
static inline void accumulate_shared_values16(Row* rows, const double (&weights)[2][16],
                                              const float* v, const double* correction) {
    for (int d=0; d<64; d+=16) {
        Vec a[4], b[4];
        for (int c=0; c<4; ++c) {
            a[c] = _mm256_load_pd(rows[0].value+d+4*c)*splat(correction[0]);
            b[c] = _mm256_load_pd(rows[1].value+d+4*c)*splat(correction[1]);
        }
        for (int key=0; key<16; ++key) {
            Vec wa = splat(weights[0][key]), wb = splat(weights[1][key]);
            for (int c=0; c<4; ++c) {
                Vec value = _mm256_cvtps_pd(_mm_loadu_ps(v+64*key+d+4*c));
                a[c] = _mm256_fmadd_pd(wa, value, a[c]);
                b[c] = _mm256_fmadd_pd(wb, value, b[c]);
            }
        }
        for (int c=0; c<4; ++c) {
            _mm256_store_pd(rows[0].value+d+4*c, a[c]);
            _mm256_store_pd(rows[1].value+d+4*c, b[c]);
        }
    }
}

// Merge sixteen scores at one common maximum. Reuse each weight across
// sixteen value channels so four independent FMA chains stay live together.
static void consume16(Row& row, const Vec* scores, const float* v, const unsigned* bits, double scale) {
    if (!(bits[0] | bits[1] | bits[2] | bits[3])) return;
    Vec logits[4];
    Vec maxima = splat(row.maximum);
    for (int g=0; g<4; ++g) {
        logits[g] = masked_score(scores[g], bits[g], scale);
        maxima = _mm256_max_pd(maxima, logits[g]);
    }
    maxima = _mm256_max_pd(maxima, _mm256_permute2f128_pd(maxima, maxima, 1));
    double next = _mm256_max_pd(maxima, _mm256_permute_pd(maxima, 5))[0];
    double correction = next == row.maximum ? 1.0 : exp_weight(splat(row.maximum - next))[0];
    alignas(32) double weights[16];
    Vec sums = splat(0);
    for (int g=0; g<4; ++g) {
        Vec w = exp_weight(logits[g] - splat(next));
        _mm256_store_pd(weights+4*g, w);
        sums += w;
    }
    row.sum = row.sum*correction + ((sums[0]+sums[1]) + (sums[2]+sums[3]));
    row.maximum = next;
    accumulate_values16(row, weights, v, correction);
}

// For nearest-even MXCSR, B+y rounds to B+round(y) at unit spacing.
// Materialize the rounded FP64 product before adding B: contracting the two
// into an FMA would change which side of a half-integer tie we land on.
static inline void shared_range(Vec x, Vec valid, Vec& remainder, Vec& multiplier) {
    Vec scaled = x*splat(1.4426950408889634);
    asm("" : "+x"(scaled));
    Vec biased = scaled+splat(0x1.8p52);
    Vec n = biased-splat(0x1.8p52);
    Vec r = _mm256_fnmadd_pd(n,splat(0.6931471803691238),x);
    remainder = _mm256_fnmadd_pd(n,splat(1.9082149292705877e-10),r);
    auto field = _mm256_slli_epi64(_mm256_castpd_si256(biased),52);
    auto power = _mm256_add_epi64(field,_mm256_set1_epi64x(0x3ff0000000000000LL));
    multiplier = _mm256_and_pd(valid,_mm256_castsi256_pd(power));
}

// Eight independent FP64 Horner accumulators cover two separately normalized rows.
// Six remainders stay in YMMs; two are explicit read-only FMA memory operands.
template<bool SharedRound, bool AllVisible = false> static void consume_pair16(Row* rows, const Vec (&dots)[2][4], const float* v,
                           const unsigned (*bits)[8], int group, double scale, bool share_values) {
    Vec rem[8], multiplier[8];
    double next[2], correction[2];
    if constexpr (!AllVisible) for (int h=0; h<2; ++h) {
        const unsigned* allow = bits[h] + group;
        if (!(allow[0] | allow[1] | allow[2] | allow[3])) {
            int other = 1-h;
            consume16(rows[other], dots[other], v, bits[other]+group, scale);
            return;
        }
    }
    for (int h=0; h<2; ++h) {
        Vec scores[4], maximum = splat(rows[h].maximum);
        for (int g=0; g<4; ++g) {
            if constexpr (AllVisible) scores[g] = dots[h][g] * splat(scale);
            else scores[g] = masked_score(dots[h][g], bits[h][group+g], scale);
            maximum = _mm256_max_pd(maximum, scores[g]);
        }
        maximum = _mm256_max_pd(maximum, _mm256_permute2f128_pd(maximum, maximum, 1));
        next[h] = _mm256_max_pd(maximum, _mm256_permute_pd(maximum, 5))[0];
        correction[h] = next[h] == rows[h].maximum ? 1.0 : exp_weight(splat(rows[h].maximum-next[h]))[0];
        for (int g=0; g<4; ++g) {
            int j = 4*h+g;
            Vec x = scores[g]-splat(next[h]);
            Vec valid = _mm256_cmp_pd(x, splat(-708), _CMP_GE_OQ);
            x = _mm256_max_pd(x, splat(-708));
            if constexpr (SharedRound) {
                shared_range(x, valid, rem[j], multiplier[j]);
                continue;
            }
            Vec n = _mm256_round_pd(x*splat(1.4426950408889634), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            Vec r = _mm256_fnmadd_pd(n, splat(0.6931471803691238), x);
            rem[j] = _mm256_fnmadd_pd(n, splat(1.9082149292705877e-10), r);
            // n is already integral in [-1021, 0]. At 1.5 * 2^52 the FP64
            // spacing is one, so the low bits of bias+n encode n exactly.
            Vec biased = n + splat(0x1.8p52);
            auto field = _mm256_slli_epi64(_mm256_castpd_si256(biased), 52);
            auto power = _mm256_add_epi64(field, _mm256_set1_epi64x(0x3ff0000000000000LL));
            multiplier[j] = _mm256_and_pd(valid, _mm256_castsi256_pd(power));
        }
    }
    Vec p[8];
    for (auto& value : p) value = splat(1./479001600);
    constexpr double coeff[] = {1./39916800,1./3628800,1./362880,1./40320,1./5040,1./720,1./120,1./24,1./6,0.5,1,1};
    #pragma GCC unroll 12
    for (double c : coeff) {
        // AT&T 132: p <- p * r + c. Early-clobber keeps all inputs live across the eight FMAs.
        asm(R"(
            vfmadd132pd %[r0], %[c], %[p0]
            vfmadd132pd %[r1], %[c], %[p1]
            vfmadd132pd %[r2], %[c], %[p2]
            vfmadd132pd %[r3], %[c], %[p3]
            vfmadd132pd %[r4], %[c], %[p4]
            vfmadd132pd %[r5], %[c], %[p5]
            vfmadd132pd %[r6], %[c], %[p6]
            vfmadd132pd %[r7], %[c], %[p7]
        )"
            : [p0] "+&x"(p[0]), [p1] "+&x"(p[1]), [p2] "+&x"(p[2]), [p3] "+&x"(p[3]),
              [p4] "+&x"(p[4]), [p5] "+&x"(p[5]), [p6] "+&x"(p[6]), [p7] "+&x"(p[7])
            : [c] "x"(splat(c)), [r0] "x"(rem[0]), [r1] "x"(rem[1]), [r2] "x"(rem[2]), [r3] "x"(rem[3]),
              [r4] "x"(rem[4]), [r5] "x"(rem[5]), [r6] "m"(rem[6]), [r7] "m"(rem[7]));
    }
    alignas(32) double weights[2][16];
    for (int h=0; h<2; ++h) {
        Vec sums = splat(0);
        for (int g=0; g<4; ++g) {
            Vec w = p[4*h+g]*multiplier[4*h+g];
            _mm256_store_pd(weights[h]+4*g,w);
            sums += w;
        }
        rows[h].sum = rows[h].sum*correction[h] + ((sums[0]+sums[1])+(sums[2]+sums[3]));
        rows[h].maximum = next[h];
        if (!share_values) accumulate_values16(rows[h],weights[h],v,correction[h]);
    }
    if (share_values) accumulate_shared_values16(rows,weights,v,correction);
}

// Split four of the eight output vectors into even/odd feature sums. The other
// four retain their original order. Each d pair uses 12 sums and four temporaries.
template<bool EarlyQ> static inline void dot12(const double* q, const double* k, Vec (&dots)[2][4]) {
    Vec sum[12] = {};
    for (int d=0; d<64; d+=2) {
        asm(R"(
            vbroadcastsd 0(%[q]), %%ymm12
            vbroadcastsd 512(%[q]), %%ymm13
            .if %c[early]
            vbroadcastsd 8(%[q]), %%ymm15
            .endif
            vmovupd 0(%[k]), %%ymm14
            vfmadd231pd %%ymm14, %%ymm12, %[a0]
            vfmadd231pd %%ymm14, %%ymm13, %[a4]
            vmovupd 2048(%[k]), %%ymm14
            vfmadd231pd %%ymm14, %%ymm12, %[a1]
            vfmadd231pd %%ymm14, %%ymm13, %[a5]
            vmovupd 4096(%[k]), %%ymm14
            vfmadd231pd %%ymm14, %%ymm12, %[a2]
            vfmadd231pd %%ymm14, %%ymm13, %[a6]
            vmovupd 6144(%[k]), %%ymm14
            vfmadd231pd %%ymm14, %%ymm12, %[a3]
            vfmadd231pd %%ymm14, %%ymm13, %[a7]
            .if !%c[early]
            vbroadcastsd 8(%[q]), %%ymm15
            .endif
            vbroadcastsd 520(%[q]), %%ymm13
            vmovupd 32(%[k]), %%ymm14
            vfmadd231pd %%ymm14, %%ymm15, %[a8]
            vfmadd231pd %%ymm14, %%ymm13, %[a10]
            vmovupd 2080(%[k]), %%ymm14
            vfmadd231pd %%ymm14, %%ymm15, %[a9]
            vfmadd231pd %%ymm14, %%ymm13, %[a11]
            vmovupd 4128(%[k]), %%ymm14
            vfmadd231pd %%ymm14, %%ymm15, %[a2]
            vfmadd231pd %%ymm14, %%ymm13, %[a6]
            vmovupd 6176(%[k]), %%ymm14
            vfmadd231pd %%ymm14, %%ymm15, %[a3]
            vfmadd231pd %%ymm14, %%ymm13, %[a7]
        )" : [a0] "+&x"(sum[0]), [a1] "+&x"(sum[1]), [a2] "+&x"(sum[2]), [a3] "+&x"(sum[3]),
             [a4] "+&x"(sum[4]), [a5] "+&x"(sum[5]), [a6] "+&x"(sum[6]), [a7] "+&x"(sum[7]),
             [a8] "+&x"(sum[8]), [a9] "+&x"(sum[9]), [a10] "+&x"(sum[10]), [a11] "+&x"(sum[11])
           : [q] "r"(q+d), [k] "r"(k+d*4), [early] "i"(int(EarlyQ))
           : "ymm12", "ymm13", "ymm14", "ymm15", "memory");
    }
    for (int h=0; h<2; ++h) for (int t=0; t<4; ++t) {
        dots[h][t] = sum[4*h+t];
        if (t<2) dots[h][t] += sum[8+2*h+t];
    }
}

// A byte match is sufficient for Boolean equality. Different nonzero byte
// representations may conservatively fall back to the generic kernel.
extern "C" __attribute__((visibility("default"))) int mask_period(const uint8_t* mask,
        ptrdiff_t stride, int rows, int keys) {
    if (stride == 0) return 1;
    for (int period=1; period<=std::min(8,rows/2); ++period) {
        const uint8_t* next = mask+period*stride;
        if (std::memcmp(mask,next,std::min(32,keys)) != 0) continue;
        if (stride == keys) {
            if (std::memcmp(mask,next,size_t(rows-period)*keys) == 0) return period;
        } else {
            int i=0;
            while (i<rows-period && std::memcmp(mask+i*stride,next+i*stride,keys)==0) ++i;
            if (i==rows-period) return period;
        }
    }
    return 0;
}

static inline void store_normalized_row(const Row& row, float* out) {
    const double denominator = row.sum ? row.sum : 1.0;
    for (int d=0; d<64; ++d) out[d] = static_cast<float>(row.value[d] / denominator);
}

// Caller packs one repeated mask class, with Q padded to two rows and K/V
// padded to sixteen keys. limits[h] counts visible keys in original order.
template<bool SharedRound> static void compressed_rows(const double* q, const double* k,
        const float* v, const int32_t* limits, int lq, double scale, float* out) {
    for (int i=0; i<lq; i+=2) {
        Row rows[2];
        int other = std::min(i+1, lq-1);
        int common = std::min(limits[i], limits[other]);
        int limit = std::max(limits[i], limits[other]);
        for (int j=0; j<limit; j+=16) {
            Vec dots[2][4];
            dot12<true>(q+ptrdiff_t(i)*64, k+ptrdiff_t(j)*64, dots);
            const float* values = v+ptrdiff_t(j)*64;
            if (j+16 <= common) {
                consume_pair16<SharedRound,true>(rows,dots,values,nullptr,0,scale,true);
            } else {
                unsigned bits[2][8] = {};
                for (int h=0; h<2; ++h) for (int g=0; g<4; ++g) {
                    int count = std::clamp(limits[h ? other : i]-j-4*g,0,4);
                    bits[h][g] = (1u<<count)-1;
                }
                consume_pair16<SharedRound>(rows,dots,values,bits,0,scale,true);
            }
        }
        for (int h=0; h<2 && i+h<lq; ++h)
            store_normalized_row(rows[h], out+ptrdiff_t(i+h)*64);
    }
}

extern "C" __attribute__((visibility("default"))) void compressed_head(const double* q, const double* k,
        const float* v, const int32_t* limits, int lq, double scale, float* out) {
    if (_MM_GET_ROUNDING_MODE() == _MM_ROUND_NEAREST) compressed_rows<true>(q,k,v,limits,lq,scale,out);
    else compressed_rows<false>(q,k,v,limits,lq,scale,out);
}

enum QkSchedule { OriginalQk, Split12, Split12Early };

template<bool SharedRound = false> static void direct16(const double* q, const double* k, const float* v, Row* rows,
                     const unsigned (&bits)[8][8], double scale, bool skip, bool eight_chains, QkSchedule schedule, bool share_values) {
    for (int r=0; r<8; r+=2) for (int g=0; g<8; g+=4) {
        Vec dots[2][4] = {};
        unsigned active = 15;
        if (skip) {
            active = 0;
            for (int t=0; t<4; ++t) if (bits[r][g+t] | bits[r+1][g+t]) active |= 1u<<t;
            if (!active) continue;
        }
        auto accumulate = [&](int d, int t) {
            Vec keys = _mm256_loadu_pd(k+(g+t)*256+d*4);
            for (int h=0; h<2; ++h)
                dots[h][t] = _mm256_fmadd_pd(splat(q[(r+h)*64+d]), keys, dots[h][t]);
        };
        if (active == 15 && schedule == Split12) {
            dot12<false>(q+r*64, k+g*256, dots);
        } else if (active == 15 && schedule == Split12Early) {
            dot12<true>(q+r*64, k+g*256, dots);
        } else if (active == 15) {
            for (int d=0; d<64; ++d) for (int t=0; t<4; ++t) accumulate(d,t);
        } else {
            for (int t=0; t<4; ++t) if (active & (1u<<t))
                for (int d=0; d<64; ++d) accumulate(d,t);
        }
        if (eight_chains) consume_pair16<SharedRound>(rows+r,dots,v+g*256,bits+r,g,scale,share_values);
        else for (int h=0; h<2; ++h) consume16(rows[r+h], dots[h], v+g*256, bits[r+h]+g, scale);
    }
}

template<class T, int R, int C> struct Matrix { T x[R][C]; };
template<class T, int R, int C> static auto quadrant(const Matrix<T,R,C>& a, int i, int j) {
    Matrix<T,R/2,C/2> b;
    for (int r=0; r<R/2; ++r) for (int c=0; c<C/2; ++c) b.x[r][c]=a.x[i*R/2+r][j*C/2+c];
    return b;
}
template<int Sign, class T, int R, int C> static auto combine(const Matrix<T,R,C>& a, const Matrix<T,R,C>& b) {
    Matrix<T,R,C> out;
    for (int i=0; i<R; ++i) for (int j=0; j<C; ++j) out.x[i][j]=a.x[i][j]+Sign*b.x[i][j];
    return out;
}

// emit receives a completed output vector. At the root it feeds softmax
// directly. Inner products are each computed once for all their consumers.
template<bool Early = false, int N, class Emit> static void winograd(const Matrix<double,N,8*N>& a,
                                                  const Matrix<Vec,8*N,N>& b, const Emit& emit) {
    if constexpr (N == 1) {
        Vec dot = splat(0);
        for (int d=0; d<8; ++d) dot=_mm256_fmadd_pd(splat(a.x[0][d]), b.x[d][0], dot);
        emit(0,0,dot);
    } else {
        auto a11=quadrant(a,0,0), a12=quadrant(a,0,1), a21=quadrant(a,1,0), a22=quadrant(a,1,1);
        auto b11=quadrant(b,0,0), b12=quadrant(b,0,1), b21=quadrant(b,1,0), b22=quadrant(b,1,1);
        auto s1=combine<1>(a21,a22), s2=combine<-1>(s1,a11), s3=combine<-1>(a11,a21);
        auto t1=combine<-1>(b12,b11), t2=combine<-1>(b22,t1), t3=combine<-1>(b22,b12);
        auto product=[](const auto& lhs, const auto& rhs) {
            Matrix<Vec,N/2,N/2> p;
            winograd<Early>(lhs,rhs,[&](int i,int j,Vec x) { p.x[i][j]=x; });
            return p;
        };
        if constexpr (Early) {
            // Emit whole quadrants in row-major order. Only U2, U3 and P5
            // cross product boundaries once C11 has been consumed.
            auto output = [&](int r, int c, const auto& quadrant) {
                for (int i=0; i<N/2; ++i) for (int j=0; j<N/2; ++j)
                    emit(r+i,c+j,quadrant.x[i][j]);
            };
            auto u2 = product(a11,b11);
            output(0,0,combine<1>(u2,product(a12,b21)));
            u2 = combine<1>(u2,product(s2,t2));
            auto p5 = product(s1,t1);
            auto u3 = combine<1>(u2,product(s3,t3));
            output(0,N/2,combine<1>(combine<1>(u2,p5),product(combine<-1>(a12,s2),b22)));
            output(N/2,N/2,combine<1>(u3,p5));
            output(N/2,0,combine<-1>(u3,product(a22,combine<-1>(t2,b21))));
            return;
        }
        auto p1=product(a11,b11), p2=product(a12,b21), p3=product(combine<-1>(a12,s2),b22);
        auto p4=product(a22,combine<-1>(t2,b21)), p5=product(s1,t1), p6=product(s2,t2), p7=product(s3,t3);
        for (int i=0; i<N/2; ++i) for (int j=0; j<N/2; ++j) {
            Vec u2=p1.x[i][j]+p6.x[i][j], u3=u2+p7.x[i][j], u4=u2+p5.x[i][j];
            emit(i,j,p1.x[i][j]+p2.x[i][j]);
            emit(i,j+N/2,u4+p3.x[i][j]);
            emit(i+N/2,j,u3-p4.x[i][j]);
            emit(i+N/2,j+N/2,u3+p5.x[i][j]);
        }
    }
}

// The native caller guarantees 32 complete keys per tile. Read each unaligned
// Boolean row once; any nonzero byte is True, including noncanonical NumPy bools.
static unsigned contiguous_mask_bits(unsigned (&bits)[8][8], const uint8_t* first,
                                     ptrdiff_t row_stride, int query_minus_key, bool causal) {
    unsigned any = 0;
    for (int r = 0; r < 8; ++r) {
        const auto* row = reinterpret_cast<const __m256i_u*>(first + r*row_stride);
        __m256i blocked = _mm256_cmpeq_epi8(_mm256_loadu_si256(row), _mm256_setzero_si256());
        uint32_t keep = ~static_cast<uint32_t>(_mm256_movemask_epi8(blocked));
        if (causal) {
            int visible = std::clamp(query_minus_key + r + 1, 0, 32);
            if (visible < 32) keep &= (uint32_t{1} << visible) - 1;
        }
        any |= keep;
        for (int g = 0; g < 8; ++g) bits[r][g] = (keep >> (4*g)) & 15u;
    }
    return any;
}

// k is packed as [key_group, feature, lane] with four adjacent keys per vector.
extern "C" __attribute__((visibility("default"))) void fused_head(
    const double* q, const double* k, const float* v, const uint8_t* mask,
    ptrdiff_t row_stride, ptrdiff_t key_stride, int lq, int lk, double scale,
    int causal, int mode, float* out) {
    enum { Direct, Winograd3, DirectSkip, Direct16, Direct16Skip, WinogradEarly, WinogradEarly16, Direct16Eight, QkSplit12, QkSplit12Early, QkMask32, QkSharedV, QkSharedRound };
    const bool share_values = mode == QkSharedV || mode == QkSharedRound;
    const bool shared_round = mode == QkSharedRound && _MM_GET_ROUNDING_MODE() == _MM_ROUND_NEAREST;
    const bool mask32 = mode == QkMask32 || share_values;
    const bool packed_mask = mask32 && mask && key_stride == 1;
    if (mask32) mode = QkSplit12Early;
    for (int i=0; i<lq; i+=8) {
        Row rows[8];
        for (int j=0; j<lk && (!causal || j<i+8); j+=32) {
            unsigned bits[8][8];
            unsigned any=0;
            if (mask32 && !mask && (!causal || j+31 <= i)) {
                for (auto& row : bits) std::fill_n(row, 8, 15u);
                any = 15;
            } else if (packed_mask) {
                any = contiguous_mask_bits(bits, mask + i*row_stride + j, row_stride, i-j, causal);
            } else for (int r=0; r<8; ++r) for (int g=0; g<8; ++g) {
                unsigned keep=0;
                for (int lane=0; lane<4; ++lane) {
                    int key=j+4*g+lane;
                    if ((!causal || key<=i+r) && (!mask || mask[(i+r)*row_stride+key*key_stride])) keep |= 1u<<lane;
                }
                bits[r][g]=keep;
                any |= keep;
            }
            if (!any) continue;
            auto emit=[&](int r,int g,Vec x) {
                consume(rows[r],x,v+ptrdiff_t(j+4*g)*64,bits[r][g],scale);
            };
            if (mode == Direct16 || mode == Direct16Skip || mode == Direct16Eight || mode == QkSplit12 || mode == QkSplit12Early) {
                if (shared_round) {
                    direct16<true>(q+ptrdiff_t(i)*64,k+ptrdiff_t(j)*64,v+ptrdiff_t(j)*64,
                                   rows,bits,scale,true,true,Split12Early,true);
                } else direct16(q+ptrdiff_t(i)*64,k+ptrdiff_t(j)*64,v+ptrdiff_t(j)*64,
                         rows,bits,scale,mode!=Direct16,mode>=Direct16Eight,
                         mode==QkSplit12 ? Split12 : mode==QkSplit12Early ? Split12Early : OriginalQk, share_values);
            } else if (mode == Winograd3 || mode == WinogradEarly || mode == WinogradEarly16) {
                Matrix<double,8,64> a;
                Matrix<Vec,64,8> b;
                for (int r=0; r<8; ++r) std::copy_n(q+ptrdiff_t(i+r)*64,64,a.x[r]);
                for (int d=0; d<64; ++d) for (int g=0; g<8; ++g)
                    b.x[d][g]=_mm256_loadu_pd(k+(ptrdiff_t(j/4+g)*64+d)*4);
                if (mode == Winograd3) winograd(a,b,emit);
                else if (mode == WinogradEarly) winograd<true>(a,b,emit);
                else {
                    // Each root quadrant emits four vectors of one row consecutively.
                    Vec scores[4];
                    winograd<true>(a,b,[&](int r,int g,Vec x) {
                        scores[g%4] = x;
                        if (g%4 == 3) consume16(rows[r],scores,v+ptrdiff_t(j+4*(g-3))*64,
                                                bits[r]+g-3,scale);
                    });
                }
            } else {
                for (int g=0; g<8; ++g) {
                    if (mode == DirectSkip) {
                        unsigned visible = 0;
                        for (int r=0; r<8; ++r) visible |= bits[r][g];
                        if (!visible) continue;
                    }
                    Vec dots[8] = {};
                    for (int d=0; d<64; ++d) {
                        Vec keys=_mm256_loadu_pd(k+(ptrdiff_t(j/4+g)*64+d)*4);
                        for (int r=0; r<8; ++r)
                            dots[r]=_mm256_fmadd_pd(splat(q[ptrdiff_t(i+r)*64+d]),keys,dots[r]);
                    }
                    for (int r=0; r<8; ++r) emit(r,g,dots[r]);
                }
            }
        }
        for (int r=0; r<8; ++r) store_normalized_row(rows[r], out+ptrdiff_t(i+r)*64);
    }
}
