#pragma once
// Opt-in packed 4x8x64 kernel. In the close worker TU include this AFTER pe.cpp
// (pe_in_range, Vec, splat and exp_weight). No dependency on promote_heads,
// head4x8, BLAS or a sibling DLL. Use the close worker's MinGW x64 flags:
// -std=c++20 -O3 -mavx2 -mfma -mstackrealign, no -ffast-math.
// Inside a single DLL entry call try_batch ONCE with heads=B*H. Caller checks
// CPU/OS AVX2+FMA support, shape, no mask/causal, FP32 type and dense forward
// strides. q/out: [heads][4][64], k/v: [heads][8][64]; out must not overlap
// inputs. A false result means untouched output: use normal validated fallback.
#include <cmath>
#include <cstdint>
#include <immintrin.h>

namespace close_microheads {
namespace detail {
inline Vec load4(const float* x) noexcept {
    return _mm256_cvtps_pd(_mm_loadu_ps(x));
}

// Four dimension-lane partial sums -> one score for each of four queries.
inline Vec reduce_queries(const Vec (&a)[4]) noexcept {
    Vec ab = _mm256_hadd_pd(a[0], a[1]);
    Vec cd = _mm256_hadd_pd(a[2], a[3]);
    return _mm256_add_pd(_mm256_permute2f128_pd(ab, cd, 0x20),
                         _mm256_permute2f128_pd(ab, cd, 0x31));
}

// Two keys x four queries: eight independent FMA chains fit in AVX2's
// sixteen registers. Neither operand is packed. Each widened Q feeds TWO
// keys before it dies; each widened K feeds all FOUR queries.
inline void score_pair(const float* q, const float* k, double scale, Vec* s) noexcept {
    Vec a[4]{}, b[4]{};
    for (int d = 0; d < 64; d += 4) {
        Vec ka = load4(k+d), kb = load4(k+64+d);
        for (int r = 0; r < 4; ++r) {
            Vec x = load4(q+64*r+d);
            a[r] = _mm256_fmadd_pd(x, ka, a[r]);
            b[r] = _mm256_fmadd_pd(x, kb, b[r]);
        }
    }
    s[0] = scale * reduce_queries(a);
    s[1] = scale * reduce_queries(b);
}

// Keep one 4-query x 12-feature output tile in registers (4 features for
// the tail). Each weight broadcast feeds up to three vectors, each widened
// V feeds all queries. Keep key order even when V has cancelling signs.
template<int Packs>
inline void weighted_tile(const double (&w)[8][4], const float* v, float* out) noexcept {
    Vec a[4][Packs]{};
    for (int j = 0; j < 8; ++j) {
        Vec x[Packs];
        for (int p = 0; p < Packs; ++p) x[p] = load4(v + 64*j + 4*p);
        for (int r = 0; r < 4; ++r) {
            Vec wt = splat(w[j][r]);
            for (int p = 0; p < Packs; ++p) a[r][p] = _mm256_fmadd_pd(wt, x[p], a[r][p]);
        }
    }
    for (int r = 0; r < 4; ++r)
        for (int p = 0; p < Packs; ++p)
            _mm_storeu_ps(out + 64*r + 4*p, _mm256_cvtpd_ps(a[r][p]));
}

inline void head(const float* q, const float* k, const float* v, double scale, float* out) noexcept {
    Vec s[8];
    for (int j = 0; j < 8; j += 2) score_pair(q, k+64*j, scale, s+j);
    Vec hi = s[0];
    for (int j = 1; j < 8; ++j) hi = _mm256_max_pd(hi, s[j]);
    Vec sum = splat(0.);
    for (Vec& x : s) {
        x = exp_weight(x-hi);
        sum += x;
    }
    Vec inv = splat(1.) / sum;
    alignas(32) double w[8][4];
    for (int j = 0; j < 8; ++j) _mm256_store_pd(w[j], s[j]*inv);
    for (int d = 0; d < 60; d += 12) weighted_tile<3>(w, v+d, out+d);
    weighted_tile<1>(w, v+60, out+60);
}
} // namespace detail

inline bool try_batch(const float* q, const float* k, const float* v,
                      std::int64_t heads, double scale, float* out) noexcept {
    if (!q || !k || !v || !out || heads < 2 || heads > 1024 ||
        !std::isfinite(scale) || std::abs(scale) > 10. ||
        _MM_GET_ROUNDING_MODE() != _MM_ROUND_NEAREST) return false;
    if (!pe_in_range(q, heads*256) || !pe_in_range(k, heads*512) ||
        !pe_in_range(v, heads*512)) return false;
    for (std::int64_t h = 0; h < heads; ++h)
        detail::head(q + h*256, k + h*512, v + h*512, scale, out + h*256);
    return true;
}
} // namespace close_microheads
