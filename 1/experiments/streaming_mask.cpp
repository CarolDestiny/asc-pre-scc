// AVX2 experiment: validate original additive bias as it is loaded for FP64 addition.
#include <cstddef>
#include <immintrin.h>
#include <limits>
#include <type_traits>

using Size = std::size_t;

struct Validity {
    __m256d lanes = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));
    bool tail = true;
    void check(__m256d x) {
        const auto in_range = _mm256_and_pd(_mm256_cmp_pd(x, _mm256_set1_pd(-1e4), _CMP_GE_OQ),
                                            _mm256_cmp_pd(x, _mm256_set1_pd(1e4), _CMP_LE_OQ));
        const auto neg_inf = _mm256_cmp_pd(x, _mm256_set1_pd(-std::numeric_limits<double>::infinity()), _CMP_EQ_OQ);
        lanes = _mm256_and_pd(lanes, _mm256_or_pd(in_range, neg_inf));
    }
    bool ok() const { return tail && _mm256_movemask_pd(lanes) == 15; }
};

template<class T, bool Add, bool Check>
inline void row(double* scores, const T* bias, Size cols, Validity& valid) {
    Size j = 0;
    for (; j + 4 <= cols; j += 4) {
        __m256d x;
        if constexpr (std::is_same_v<T, double>) x = _mm256_loadu_pd(bias + j);
        else x = _mm256_cvtps_pd(_mm_loadu_ps(bias + j));
        if constexpr (Check) valid.check(x);
        if constexpr (Add) _mm256_storeu_pd(scores + j, _mm256_add_pd(_mm256_loadu_pd(scores + j), x));
    }
    for (; j < cols; ++j) {
        const double x = bias[j];
        if constexpr (Check) valid.tail &= (x >= -1e4 && x <= 1e4) || x == -std::numeric_limits<double>::infinity();
        if constexpr (Add) scores[j] += x;
    }
}

template<class T>
int add(double* scores, const T* bias, Size b, Size h, Size rows, Size cols,
        Size sb, Size sh, Size sr, Size bb, Size bh, Size br) {
    Validity valid;
    for (Size i = 0; i < b; ++i) {
        for (Size j = 0; j < h; ++j) {
            auto* s = scores + i * sb + j * sh;
            const auto* x = bias + i * bb + j * bh;
            // Broadcasted batches/heads share validation, but each gets its own addition.
            if ((!i || bb) && (!j || bh)) {
                for (Size r = 0; r < rows; ++r) row<T, true, true>(s + r * sr, x + r * br, cols, valid);
            } else {
                for (Size r = 0; r < rows; ++r) row<T, true, false>(s + r * sr, x + r * br, cols, valid);
            }
        }
    }
    return !valid.ok();
}

template<class T>
int check(const T* bias, Size b, Size h, Size rows, Size cols, Size bb, Size bh, Size br) {
    Validity valid;
    for (Size i = 0; i < (bb ? b : 1); ++i)
        for (Size j = 0; j < (bh ? h : 1); ++j)
            for (Size r = 0; r < rows; ++r) row<T, false, true>(nullptr, bias + i * bb + j * bh + r * br, cols, valid);
    return !valid.ok();
}

extern "C" __declspec(dllexport) int stream_mask_add(
    double* scores, const void* bias, Size width, Size b, Size h, Size rows, Size cols,
    Size sb, Size sh, Size sr, Size bb, Size bh, Size br) {
    if (width == 8) return add(scores, static_cast<const double*>(bias), b, h, rows, cols, sb, sh, sr, bb, bh, br);
    return add(scores, static_cast<const float*>(bias), b, h, rows, cols, sb, sh, sr, bb, bh, br);
}

extern "C" __declspec(dllexport) int stream_mask_check(
    const void* bias, Size width, Size b, Size h, Size rows, Size cols, Size bb, Size bh, Size br) {
    if (width == 8) return check(static_cast<const double*>(bias), b, h, rows, cols, bb, bh, br);
    return check(static_cast<const float*>(bias), b, h, rows, cols, bb, bh, br);
}
