#pragma once
// Dense, unmasked, non-causal, one head. Include after fused.cpp (exp_weight).
#include "general_compute.hpp"
#include <cmath>
#include <memory>
#include <new>

namespace r4_wide {
using I = std::int64_t;
enum class Path { r3, r4 };

// Same admission rule as R3's panel branch. The explicit head() path does
// NOT test this size heuristic, so small shapes can exercise both kernels.
inline bool eligible(I m, I n, I d, I dv, int kind, bool causal) {
    return !kind && !causal && d >= 1024 && (std::min)(m,n) >= 1024 && dv > 0 && dv <= d/8;
}

// Caps, not alignment requirements. Smaller caps are useful for forcing tails.
struct Tiles { I keys = 1024; I rows = std::numeric_limits<I>::max(); };

namespace detail {
inline std::size_t count(I a, I b) {
    // Both dimensions positive; keep allocation and pointer differences representable.
    constexpr auto max = std::numeric_limits<std::ptrdiff_t>::max() / I(sizeof(double));
    if (a > max/b) throw std::bad_array_new_length();
    return static_cast<std::size_t>(a*b);
}
}

// pack(t, first_row, rows, double* dst): widen FP32 rows AND check finiteness;
// t=0/1/2 for Q/K/V, widths d/d/dv. Use the existing byte-strided batch pack.
// gemm(transpose_rhs,m,n,k,A,B,C): contiguous row-major doubles, beta=0.
// out: contiguous [m,dv] FP32, not aliased to inputs. Positive dimensions,
// positive tile caps. Status 0/1/2 as in sdpa_batch; bad_alloc propagates.
// No environment dispatch, persistent workspace, thread pool or BLAS setting changes.
template<class Pack, class Gemm>
inline int head(Path path, I m, I n, I d, I dv, double scale, float* out,
                Pack pack, Gemm gemm, Tiles caps = {}) {
    if (!std::isfinite(scale) || std::abs(scale) > 10) return 1;
    if (m <= 0 || n <= 0 || d <= 0 || dv <= 0 || caps.keys <= 0 || caps.rows <= 0) return 5;
    auto no_bias = [](I,I) { return 0.; };
    using detail::count;
    if (path == Path::r3) {
        // Control: the original panel branch, including its whole-head packing.
        std::vector<double> q(count(m,d)), k(count(n,d)), v(count(n,dv));
        if (!pack(0,0,m,q.data()) || !pack(1,0,n,k.data()) || !pack(2,0,n,v.data())) return 2;
        general_head(q.data(),k.data(),v.data(),out,m,n,d,dv,scale,0,false,no_bias,gemm);
        return 0;
    }

    const I kb = (std::min)({n, caps.keys, (std::max)(I(1), (I(1)<<23)/(std::max)(d,dv))});
    const I rb = (std::min)({m, caps.rows, (std::max)(I(1), (I(1)<<23)/kb),
                            (std::max)(I(1), (I(1)<<21)/dv)});
    // Every buffer except the row statistics is fully overwritten before read.
    // In particular, avoid touching the full Q allocation before conversion.
    auto buf = [](I a, I b) { return std::make_unique_for_overwrite<double[]>(detail::count(a,b)); };
    auto q = buf(m,d), k = buf(kb,d), v = buf(kb,dv), scores = buf(rb,kb), acc = buf(m,dv);
    auto part = n > kb ? buf(rb,dv) : nullptr;
    std::vector<double> mx(m,-std::numeric_limits<double>::infinity()), sum(m,0.), correction(rb);
    if (!pack(0,0,m,q.get())) return 2;

    // Key-major traversal: even if rb < m, K and V are never reconverted.
    for (I j = 0; j < n; ) {
        const I cols = (std::min)(kb,n-j);
        if (!pack(1,j,cols,k.get()) || !pack(2,j,cols,v.get())) return 2;
        for (I i = 0; i < m; ) {
            const I rows = (std::min)(rb,m-i);
            gemm(true,rows,cols,d,q.get()+i*d,k.get(),scores.get());
            for (I r = 0; r < rows; ++r)
                correction[r] = sdpa_general_detail::weights(scores.get()+r*cols,cols,cols,i+r,j,
                    scale,0,no_bias,mx[i+r],sum[i+r]);
            double* dst = acc.get()+i*dv;
            gemm(false,rows,dv,cols,scores.get(),v.get(),j ? part.get() : dst);
            if (j) for (I r = 0; r < rows; ++r)
                for (I h = 0; h < dv; ++h)
                    dst[r*dv+h] = dst[r*dv+h]*correction[r] + part[r*dv+h];
            i += rows;
        }
        j += cols;
    }
    for (I i = 0; i < m; ++i) {
        const double inv = 1./sum[i];  // finite logits, n > 0 => denominator >= 1
        for (I h = 0; h < dv; ++h) out[i*dv+h] = static_cast<float>(acc[i*dv+h]*inv);
    }
    return 0;
}
} // namespace r4_wide
