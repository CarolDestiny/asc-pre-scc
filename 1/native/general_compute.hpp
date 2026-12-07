#pragma once

// Include after fused.cpp in the AVX2/FMA translation unit (uses exp_weight).
#include <algorithm>
#include <cstdint>
#include <immintrin.h>
#include <limits>
#include <vector>

namespace sdpa_general_detail {
using std::int64_t;

inline double sum4(__m256d x) {
    __m128d s = _mm_add_pd(_mm256_castpd256_pd128(x), _mm256_extractf128_pd(x, 1));
    return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
}

inline double dot(const double* a, const double* b, int64_t d) {
    __m256d x = _mm256_setzero_pd(), y = x;
    int64_t h = 0;
    for (; h + 8 <= d; h += 8) {
        x = _mm256_fmadd_pd(_mm256_loadu_pd(a+h), _mm256_loadu_pd(b+h), x);
        y = _mm256_fmadd_pd(_mm256_loadu_pd(a+h+4), _mm256_loadu_pd(b+h+4), y);
    }
    double s = sum4(_mm256_add_pd(x, y));
    for (; h < d; ++h) s += a[h] * b[h];
    return s;
}

// Replace the live prefix of the score row by unnormalised probabilities.
// Prefix and previous tiles now use the same maximum. The caller rescales
// the previous PV numerator by exactly the same correction as the denominator.
template<class Bias>
inline double weights(double* s, int64_t live, int64_t cols, int64_t i, int64_t j0,
                      double scale, int mask_kind, Bias& bias, double& maximum, double& sum) {
    constexpr double empty = -std::numeric_limits<double>::infinity();
    if (mask_kind == 0) {
        for (int64_t j = 0; j < live; ++j) s[j] *= scale;
    } else {
        // Both explicit mask kinds deliver their bias in logit units.
        for (int64_t j = 0; j < live; ++j) s[j] = s[j] * scale + bias(i, j0+j);
    }
    __m256d mx = _mm256_set1_pd(maximum);
    int64_t j = 0;
    for (; j + 4 <= live; j += 4) mx = _mm256_max_pd(mx, _mm256_loadu_pd(s+j));
    __m128d pair = _mm_max_pd(_mm256_castpd256_pd128(mx), _mm256_extractf128_pd(mx, 1));
    double next = _mm_cvtsd_f64(_mm_max_sd(pair, _mm_unpackhi_pd(pair, pair)));
    for (; j < live; ++j) next = (std::max)(next, s[j]);
    if (next == empty) { // Never form -inf - -inf on an empty row.
        std::fill_n(s, cols, 0.0);
        return 1.0;
    }
    double correction = next == maximum ? 1.0 : (maximum == empty ? 0.0 :
        _mm_cvtsd_f64(_mm256_castpd256_pd128(exp_weight(_mm256_set1_pd(maximum-next)))));
    maximum = next;
    mx = _mm256_set1_pd(next);
    __m256d total = _mm256_setzero_pd();
    for (j = 0; j + 4 <= live; j += 4) {
        __m256d w = exp_weight(_mm256_sub_pd(_mm256_loadu_pd(s+j), mx));
        _mm256_storeu_pd(s+j, w);
        total = _mm256_add_pd(total, w);
    }
    if (j < live) {
        __m256i lanes = _mm256_cmpgt_epi64(_mm256_set1_epi64x(live-j), _mm256_setr_epi64x(0,1,2,3));
        __m256d logits = _mm256_blendv_pd(mx, _mm256_maskload_pd(s+j, lanes), _mm256_castsi256_pd(lanes));
        __m256d w = _mm256_and_pd(exp_weight(_mm256_sub_pd(logits, mx)), _mm256_castsi256_pd(lanes));
        _mm256_maskstore_pd(s+j, lanes, w);
        total = _mm256_add_pd(total, w);
    }
    std::fill(s+live, s+cols, 0.0);
    sum = sum * correction + sum4(total);
    return correction;
}

inline void direct_pv(const double* w, const double* v, double* dst,
                      int64_t rows, int64_t cols, int64_t dv) {
    for (int64_t i = 0; i < rows; ++i, w += cols, dst += dv) {
        std::fill_n(dst, dv, 0.0);
        for (int64_t j = 0; j < cols; ++j) {
            if (w[j] == 0.0) continue;
            const double* b = v+j*dv;
            __m256d a = _mm256_set1_pd(w[j]);
            int64_t h = 0;
            for (; h + 4 <= dv; h += 4)
                _mm256_storeu_pd(dst+h, _mm256_fmadd_pd(a, _mm256_loadu_pd(b+h), _mm256_loadu_pd(dst+h)));
            for (; h < dv; ++h) dst[h] += w[j] * b[h];
        }
    }
}
} // namespace sdpa_general_detail

template<class Bias, class Gemm>
void general_head(const double* q, const double* k, const double* v, float* out,
                  std::int64_t m, std::int64_t n, std::int64_t d, std::int64_t dv,
                  double scale, int mask_kind, bool causal, Bias bias, Gemm gemm) {
    using std::int64_t;
    namespace detail = sdpa_general_detail;
    constexpr double empty = -std::numeric_limits<double>::infinity();
    if (m == 0 || dv == 0) return;
    if (causal) n = (std::min)(n, m); // upper-left causal mask, j <= i
    if (n <= 1) {
        for (int64_t i = 0; i < m; ++i) {
            float* dst = out+i*dv;
            if (n == 0 || (mask_kind != 0 && bias(i, 0) == empty)) std::fill_n(dst, dv, 0.f);
            else std::copy_n(v, dv, dst); // softmax of one live key is exactly one
        }
        return;
    }

    // A threaded GEMM needs substantial panels; avoid dozens of 64-row calls.
    // Cap scores at 16 MiB normally, 64 MiB for compute-heavy wide reductions.
    const bool wide=d>=1024 && !causal;
    const int64_t slots=wide ? (1LL<<23) : (1LL<<21);
    const int64_t cols_target=(std::min)(n,wide ? int64_t(1024) : int64_t(2048));
    const int64_t rb=(std::min)({m,causal ? int64_t(256) : slots/cols_target,
                                 (std::max)(int64_t(1),int64_t(1<<21)/dv)});
    const int64_t kb=(std::min)(n, slots/rb);
    std::vector<double> scores(rb*kb), acc(rb*dv), part(n > kb ? rb*dv : 0);
    std::vector<double> maximum(rb), sum(rb), correction(rb);
    for (int64_t i0 = 0; i0 < m; ) {
        const int64_t rows = (std::min)(rb, m-i0);
        const int64_t end = causal ? (std::min)(n, i0+rows) : n;
        std::fill_n(maximum.data(), rows, empty);
        std::fill_n(sum.data(), rows, 0.0);
        for (int64_t j0 = 0; j0 < end; ) {
            const int64_t cols = (std::min)(kb, end-j0);
            double* s = scores.data();
            if (d == 0) std::fill_n(s, rows*cols, 0.0);
            else if (rows == 1 || cols == 1 || d <= 2048/(rows*cols)) {
                for (int64_t i = 0; i < rows; ++i)
                    for (int64_t j = 0; j < cols; ++j)
                        s[i*cols+j] = detail::dot(q+(i0+i)*d, k+(j0+j)*d, d);
            } else gemm(true, rows, cols, d, q+i0*d, k+j0*d, s);

            for (int64_t i = 0; i < rows; ++i) {
                const int64_t live = causal ? (std::min)(cols, (std::max)(int64_t(0), i0+i+1-j0)) : cols;
                correction[i] = detail::weights(s+i*cols, live, cols, i0+i, j0, scale,
                                                mask_kind, bias, maximum[i], sum[i]);
            }
            double* block = j0 == 0 ? acc.data() : part.data();
            if (rows == 1 || cols <= 2 || dv <= 2048/(rows*cols))
                detail::direct_pv(s, v+j0*dv, block, rows, cols, dv);
            else gemm(false, rows, dv, cols, s, v+j0*dv, block);
            if (j0 != 0) {
                for (int64_t i = 0; i < rows; ++i) {
                    double* dst = acc.data()+i*dv;
                    for (int64_t h = 0; h < dv; ++h) dst[h] = dst[h]*correction[i] + block[i*dv+h];
                }
            }
            j0 += cols;
        }
        for (int64_t i = 0; i < rows; ++i) {
            float* dst = out+(i0+i)*dv;
            if (sum[i] == 0.0) std::fill_n(dst, dv, 0.f);
            else {
                const double inv = 1.0/sum[i];
                for (int64_t h = 0; h < dv; ++h) dst[h] = static_cast<float>(acc[i*dv+h]*inv);
            }
        }
        i0 += rows;
    }
}
