// Optional Windows P/E scheduler. Keep the existing serial DLL and diagnostic
// builds independent. Build this translation unit, not pe.cpp + fused.cpp.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <atomic>
#include "fused.cpp"
#include "pe_pool.hpp"
#include "pe_queries.inc"

// Check the entire original input, including a causally pruned tail. Compare
// ordered within [-10,10]; an outlier or NaN goes through normal validation in
// Python. The fast path must not silently skip a nonfinite masked-out value.
static bool pe_in_range(const float* a, int64_t n) {
    const auto sign = _mm256_set1_ps(-0.0f), bound = _mm256_set1_ps(10.0f);
    auto ok = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
    int64_t i=0;
    for (; i+8<=n; i+=8) {
        auto x = _mm256_andnot_ps(sign, _mm256_loadu_ps(a+i));
        ok = _mm256_and_ps(ok, _mm256_cmp_ps(x, bound, _CMP_LE_OQ));
    }
    if (_mm256_movemask_ps(ok) != 255) return false;
    for (; i<n; ++i) if (!(std::fabs(a[i]) <= 10)) return false;
    return true;
}
extern "C" __declspec(dllexport) int pe_validate(const float* q, int64_t nq,
        const float* k, const float* v, int64_t nk) noexcept {
    try {
        if (nq + 2*nk < 131072)
            return pe_in_range(q,nq) && pe_in_range(k,nk) && pe_in_range(v,nk);
        auto& pool = pe::pool();
        // Split each input contiguously (no interleaved cache-line access).
        std::atomic<bool> valid{true};
        const int threads = pool.size();
        pool.run([&](int w){
            auto cover = [&](const float* a,int64_t n){
                int64_t blocks = (n+63)/64;
                int64_t lo = std::min(n, (blocks*w/threads)*64);
                int64_t hi = std::min(n, (blocks*(w+1)/threads)*64);
                return pe_in_range(a+lo, hi-lo);
            };
            if (!(cover(q,nq) && cover(k,nk) && cover(v,nk))) valid.store(false, std::memory_order_relaxed);
        });
        return valid.load(std::memory_order_relaxed) ? 1 : 0;
    } catch (...) { return -1; }
}

#include "pe_keys_heads.inc"
