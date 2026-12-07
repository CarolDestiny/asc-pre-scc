#pragma once
// Include after pe.cpp. Dense single-query decode, D = Dv = 64.
namespace close_decode2_detail {

// Four independent keys share each pair of widened Q vectors. Keep the two
// dot chains per key and the pairwise reduction of the checked FP64 kernel.
static inline Vec scores4(const Vec* q, const float* k, int count, double scale,
                          __m256& valid) {
    const float* keys[4];
    for (int h = 0; h < 4; ++h) keys[h] = k + 64 * std::min(h, count - 1);
    Vec lo[4] = {}, hi[4] = {};
    for (int d = 0; d < 64; d += 8) {
        Vec qlo = q[d/4], qhi = q[d/4 + 1];
        for (int h = 0; h < 4; ++h) {
            auto x = _mm256_loadu_ps(keys[h] + d);
            valid = _mm256_and_ps(valid, pe_kh::within_bound(x));
            lo[h] = _mm256_fmadd_pd(qlo, _mm256_cvtps_pd(_mm256_castps256_ps128(x)), lo[h]);
            hi[h] = _mm256_fmadd_pd(qhi, _mm256_cvtps_pd(_mm256_extractf128_ps(x, 1)), hi[h]);
        }
    }
    Vec ab = _mm256_hadd_pd(lo[0]+hi[0], lo[1]+hi[1]);
    Vec cd = _mm256_hadd_pd(lo[2]+hi[2], lo[3]+hi[3]);
    Vec s = (_mm256_permute2f128_pd(ab, cd, 0x20) + _mm256_permute2f128_pd(ab, cd, 0x31)) * splat(scale);
    // Scratch has room for a padded quartet; inputs never need padding.
    if (count != 4) {
        auto live = _mm256_cmp_pd(_mm256_setr_pd(0,1,2,3), splat(count), _CMP_LT_OQ);
        s = _mm256_blendv_pd(splat(neg_inf), s, live);
    }
    return s;
}

static inline bool shard(const Vec* q, const float* k, const float* v, ptrdiff_t n,
                         double scale, double* weights, Row& row) {
    auto valid = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
    Vec mx = splat(neg_inf);
    for (ptrdiff_t j = 0; j < n; j += 4) {
        Vec s = scores4(q, k + j*64, int(std::min<ptrdiff_t>(4,n-j)), scale, valid);
        _mm256_storeu_pd(weights + j, s);
        mx = _mm256_max_pd(mx, s);
    }
    if (_mm256_movemask_ps(valid) != 255) return false;
    row.maximum = std::max(std::max(mx[0],mx[1]), std::max(mx[2],mx[3]));
    Vec sum = splat(0.0);
    for (ptrdiff_t j = 0; j < n; j += 4) {
        Vec w = exp_weight(_mm256_loadu_pd(weights+j) - splat(row.maximum));
        _mm256_storeu_pd(weights+j,w);
        sum += w;
    }
    row.sum = (sum[0]+sum[1]) + (sum[2]+sum[3]);

    // Finish both 32-channel halves of an 8 KiB V block before advancing.
    // Each V element is loaded once, including rows whose weight is zero.
    for (ptrdiff_t j0 = 0; j0 < n; j0 += 32) {
        const ptrdiff_t end = std::min(n,j0+32);
        for (int d = 0; d < 64; d += 32) {
            Vec acc[8];
            for (int i = 0; i < 8; ++i) acc[i] = _mm256_load_pd(row.value+d+4*i);
            for (ptrdiff_t j = j0; j < end; ++j) {
                Vec w = splat(weights[j]);
                for (int i = 0; i < 4; ++i) {
                    auto x = _mm256_loadu_ps(v+j*64+d+8*i);
                    valid = _mm256_and_ps(valid,pe_kh::within_bound(x));
                    acc[2*i] = _mm256_fmadd_pd(w,_mm256_cvtps_pd(_mm256_castps256_ps128(x)),acc[2*i]);
                    acc[2*i+1] = _mm256_fmadd_pd(w,_mm256_cvtps_pd(_mm256_extractf128_ps(x,1)),acc[2*i+1]);
                }
            }
            for (int i = 0; i < 8; ++i) _mm256_store_pd(row.value+d+4*i,acc[i]);
        }
    }
    return _mm256_movemask_ps(valid) == 255;
}
} // namespace close_decode2_detail

inline bool close_decode2(const float* q, const float* k, const float* v,
                          int n, double scale, float* out) {
    if (!q || !k || !v || !out || n <= 0 || !(std::abs(scale) <= 10.0) ||
        _MM_GET_ROUNDING_MODE() != _MM_ROUND_NEAREST || !pe_in_range(q,64)) return false;
    Vec query[16];
    for (int d = 0; d < 64; d += 4) query[d/4] = _mm256_cvtps_pd(_mm_loadu_ps(q+d));

    auto& pool = pe::pool();
    constexpr int unit = 32;
    auto slices = pool.boundaries(1+(n-1)/unit,nullptr);
    // Convert lane-strided quotas to contiguous shards without changing the
    // number of units assigned to any P/E worker. Only the last unit is short.
    std::vector<ptrdiff_t> cuts(slices.size()+1);
    for (size_t w = 0; w < slices.size(); ++w) {
        auto s = slices[w];
        int count = (s.end-s.begin+s.step-1)/s.step;
        cuts[w+1] = std::min<ptrdiff_t>(n,cuts[w]+ptrdiff_t(count)*unit);
    }
    std::vector<double> weights((size_t(n)+3) & ~size_t(3));
    std::vector<Row> partial(slices.size());
    std::atomic<bool> valid{true};
    pool.run([&](int w) {
        ptrdiff_t start = cuts[w], len = cuts[w+1]-start;
        if (len && !close_decode2_detail::shard(query,k+64*start,v+64*start,len,scale,
                                                weights.data()+start,partial[w]))
            valid.store(false,std::memory_order_relaxed);
    });
    if (!valid.load(std::memory_order_relaxed)) return false;

    Row total;
    for (const Row& r : partial) total.maximum = std::max(total.maximum,r.maximum);
    for (const Row& r : partial) if (r.sum != 0.0) {
        double f = std::exp(r.maximum-total.maximum);
        total.sum += f*r.sum;
        for (int d = 0; d < 64; d += 4)
            _mm256_store_pd(total.value+d,_mm256_fmadd_pd(splat(f),_mm256_load_pd(r.value+d),
                                                          _mm256_load_pd(total.value+d)));
    }
    store_normalized_row(total,out);
    return true;
}
