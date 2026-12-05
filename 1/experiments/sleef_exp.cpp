// Diagnostic C ABI. Only the contiguous last axis is required; a cropped
// NumPy tile can have padding between rows, heads, or batches.
#include <cstddef>
#include <immintrin.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <sleefinline_avx2.h>

static inline void exp_row(double* row, std::size_t n) {
    std::size_t j = 0;
    for (; j + 4 <= n; j += 4) {
        const __m256d x = _mm256_loadu_pd(row + j);
        _mm256_storeu_pd(row + j, Sleef_expd4_u10avx2(x));
    }
    if (j != n) {
        const __m256i mask = _mm256_set_epi64x(0, -(n - j >= 3), -(n - j >= 2), -1);
        const __m256d x = _mm256_maskload_pd(row + j, mask);
        _mm256_maskstore_pd(row + j, mask, Sleef_expd4_u10avx2(x));
    }
}

extern "C" __declspec(dllexport) void sleef_exp_tile(
    double* data, std::size_t b, std::size_t h, std::size_t rows, std::size_t cols,
    std::size_t sb, std::size_t sh, std::size_t sr) {
    for (std::size_t bi = 0; bi < b; ++bi)
        for (std::size_t hi = 0; hi < h; ++hi)
            for (std::size_t i = 0; i < rows; ++i)
                exp_row(data + bi * sb + hi * sh + i * sr, cols);
}
