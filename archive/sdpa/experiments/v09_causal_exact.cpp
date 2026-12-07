// Diagnostic exact causal SDPA for D=64. The build driver supplies the
// unmodified v09 source from Git and the existing SLEEF AVX2 header.
#include <cstdint>
#include <cmath>
#include <limits>
#include <type_traits>
#include "qk64_w2.cpp"
#include <float.h>
#include <string.h>
#include <sleefinline_avx2.h>

struct Trace {
    std::uint64_t tiles, positions, winograd_positions, diagonal_positions;
    std::uint64_t pack_ns, qk_ns, softmax_ns, pv_ns;
};

template<int W>
static void pack(const double* input, I rows, double* packed) {
    for (I start = 0; start < rows; start += W) {
        const I width = std::min<I>(W, rows - start);
        for (I f = 0; f < 64; ++f) {
            for (I lane = 0; lane < width; ++lane)
                packed[f * W + lane] = input[(start + lane) * 64 + f];
            for (I lane = width; lane < W; ++lane)
                packed[f * W + lane] = 0;
        }
        packed += 64 * W;
    }
}

static void classical_rectangle(const double* q, const double* k, double* out, I rows, I cols) {
    alignas(32) double local[6 * 8];
    for (I row = 0; row < rows; row += 6) {
        for (I col = 0; col < cols; col += 8) {
            if (row + 6 <= rows && col + 8 <= cols) {
                micro<6, 8, 64, 8, false>(q + row * 64, k + col * 64, out + row * cols + col, cols * sizeof(double));
            } else {
                micro<6, 8, 64, 8, false>(q + row * 64, k + col * 64, local, 8 * sizeof(double));
                for (I r = 0; r < std::min<I>(6, rows - row); ++r)
                    std::copy_n(local + r * 8, std::min<I>(8, cols - col), out + (row + r) * cols + col);
            }
        }
    }
}

static I winograd_positions(I rows, I cols, const double* out) {
    // Match the fixed twolevel<12,4,false,2> geometry in the archived source.
    if (cols % 4 || (reinterpret_cast<std::uintptr_t>(out) & 31)) return 0;
    const I mp = ((rows + 5) / 6 + 3) / 4, np = ((cols + 7) / 8 + 3) / 4;
    const I im = std::max<I>(0, rows / 6 - 3 * mp) / 12 * 12;
    const I jn = std::max<I>(0, cols / 8 - 3 * np) / 4 * 4;
    return (4 * 6 * im) * (4 * 8 * jn);
}

static void causal_row_qk(const double* query, const double* keys, I count, double* out) {
    I col = 0;
    for (; col + 4 <= count; col += 4) {
        const double* k = keys + (col / 8) * 64 * 8 + col % 8;
        __m256d a = _mm256_setzero_pd(), b = a, c = a, d = a;
        for (I f = 0; f < 64; f += 4) {
            a = _mm256_fmadd_pd(_mm256_set1_pd(query[f]), _mm256_load_pd(k + f * 8), a);
            b = _mm256_fmadd_pd(_mm256_set1_pd(query[f + 1]), _mm256_load_pd(k + (f + 1) * 8), b);
            c = _mm256_fmadd_pd(_mm256_set1_pd(query[f + 2]), _mm256_load_pd(k + (f + 2) * 8), c);
            d = _mm256_fmadd_pd(_mm256_set1_pd(query[f + 3]), _mm256_load_pd(k + (f + 3) * 8), d);
        }
        _mm256_storeu_pd(out + col, _mm256_add_pd(_mm256_add_pd(a, b), _mm256_add_pd(c, d)));
    }
    for (; col < count; ++col) {
        const double* k = keys + (col / 8) * 64 * 8 + col % 8;
        double acc = 0;
        for (I f = 0; f < 64; ++f) acc = std::fma(query[f], k[f * 8], acc);
        out[col] = acc;
    }
}

template<class Mask>
static double apply_bias(double* scores, I count, const Mask* bias, I stride, double maximum) {
    for (I col = 0; col < count; ++col) {
        if constexpr (std::is_same_v<Mask, std::uint8_t>) {
            if (!bias[col * stride]) scores[col] = -std::numeric_limits<double>::infinity();
        } else {
            scores[col] += bias[col * stride];
        }
        maximum = std::max(maximum, scores[col]);
    }
    return maximum;
}

static double weights(double* scores, I count, double maximum) {
    __m256d sum = _mm256_setzero_pd(), center = _mm256_set1_pd(maximum);
    I col = 0;
    for (; col + 4 <= count; col += 4) {
        const __m256d w = Sleef_expd4_u10avx2(_mm256_sub_pd(_mm256_loadu_pd(scores + col), center));
        _mm256_storeu_pd(scores + col, w);
        sum = _mm256_add_pd(sum, w);
    }
    alignas(32) double lanes[4];
    _mm256_store_pd(lanes, sum);
    double result = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    for (; col < count; ++col) {
        scores[col] = std::exp(scores[col] - maximum);
        result += scores[col];
    }
    return result;
}

static void accumulate_value(const double* scores, const double* v, double* out,
                             I count, I dv, double rescale) {
    const __m256d scale = _mm256_set1_pd(rescale);
    I j = 0;
    for (; j + 16 <= dv; j += 16) {
        __m256d a = _mm256_mul_pd(_mm256_loadu_pd(out + j), scale);
        __m256d b = _mm256_mul_pd(_mm256_loadu_pd(out + j + 4), scale);
        __m256d c = _mm256_mul_pd(_mm256_loadu_pd(out + j + 8), scale);
        __m256d d = _mm256_mul_pd(_mm256_loadu_pd(out + j + 12), scale);
        for (I col = 0; col < count; ++col) {
            const __m256d w = _mm256_set1_pd(scores[col]);
            const double* p = v + col * dv + j;
            a = _mm256_fmadd_pd(w, _mm256_loadu_pd(p), a);
            b = _mm256_fmadd_pd(w, _mm256_loadu_pd(p + 4), b);
            c = _mm256_fmadd_pd(w, _mm256_loadu_pd(p + 8), c);
            d = _mm256_fmadd_pd(w, _mm256_loadu_pd(p + 12), d);
        }
        _mm256_storeu_pd(out + j, a);
        _mm256_storeu_pd(out + j + 4, b);
        _mm256_storeu_pd(out + j + 8, c);
        _mm256_storeu_pd(out + j + 12, d);
    }
    for (; j < dv; ++j) {
        double acc = rescale * out[j];
        for (I col = 0; col < count; ++col) acc = std::fma(scores[col], v[col * dv + j], acc);
        out[j] = acc;
    }
}

extern "C" __declspec(dllexport) int v09_exact_head(
    const double* query, const double* key, const double* value, float* out, const void* mask,
    I lq, I lk, I dv, I qb, I kb, I mask_type, I mask_row, I mask_col, int winograd, Trace* trace) {
    constexpr double empty = -std::numeric_limits<double>::infinity();
    Buf packed_q((qb + 5) / 6 * 6 * 64), packed_k((kb + 7) / 8 * 8 * 64);
    Buf scores(qb * kb), numerator(qb * dv), maxima(qb), denominator(qb), rescale(qb);
    if (!packed_q.x || !packed_k.x || !scores.x || !numerator.x || !maxima.x || !denominator.x || !rescale.x)
        return 1;
    for (I qi = 0; qi < lq; qi += qb) {
        const I qj = std::min(qi + qb, lq), last_key = std::min(lk, qj);
        std::fill_n(numerator.x, (qj - qi) * dv, 0.0);
        std::fill_n(maxima.x, qj - qi, empty);
        std::fill_n(denominator.x, qj - qi, 0.0);
        for (I ki = 0; ki < last_key; ki += kb) {
            const I kj = std::min(ki + kb, last_key), cols = kj - ki;
            const I first = std::max(qi, ki), full = std::max(qi, kj - 1), rows = qj - full;
            double* rectangle = scores.x + (full - first) * cols;
            auto t = trace ? ns() : 0;
            pack<8>(key + ki * 64, cols, packed_k.x);
            pack<6>(query + full * 64, rows, packed_q.x);
            if (trace) trace->pack_ns += ns() - t;
            t = trace ? ns() : 0;
            for (I row = first; row < full; ++row)
                causal_row_qk(query + row * 64, packed_k.x, row - ki + 1, scores.x + (row - first) * cols);
            const I wino = winograd ? winograd_positions(rows, cols, rectangle) : 0;
            if (wino) {
                if (qk64_w2(packed_q.x, packed_k.x, rectangle, rows, cols)) return 1;
            } else {
                classical_rectangle(packed_q.x, packed_k.x, rectangle, rows, cols);
            }
            if (trace) {
                trace->qk_ns += ns() - t;
                ++trace->tiles;
                trace->winograd_positions += wino;
                trace->positions += rows * cols;
            }
            t = trace ? ns() : 0;
            for (I row = first; row < qj; ++row) {
                const I count = std::min(cols, row - ki + 1), r = row - qi;
                double* data = scores.x + (row - first) * cols;
                const I bias_offset = row * mask_row + ki * mask_col;
                double maximum = maxima.x[r];
                switch (mask_type) {
                case 1: maximum = apply_bias(data, count, static_cast<const std::uint8_t*>(mask) + bias_offset, mask_col, maximum); break;
                case 2: maximum = apply_bias(data, count, static_cast<const float*>(mask) + bias_offset, mask_col, maximum); break;
                case 3: maximum = apply_bias(data, count, static_cast<const double*>(mask) + bias_offset, mask_col, maximum); break;
                default: maximum = std::max(maximum, *std::max_element(data, data + count));
                }
                const double safe = std::isfinite(maximum) ? maximum : 0.0;
                rescale.x[r] = std::exp(maxima.x[r] - safe);
                denominator.x[r] = rescale.x[r] * denominator.x[r] + weights(data, count, safe);
                maxima.x[r] = maximum;
                if (trace && row < full) {
                    trace->positions += count;
                    trace->diagonal_positions += count;
                }
            }
            if (trace) trace->softmax_ns += ns() - t;
            t = trace ? ns() : 0;
            for (I row = first; row < qj; ++row) {
                const I count = std::min(cols, row - ki + 1), r = row - qi;
                accumulate_value(scores.x + (row - first) * cols, value + ki * dv,
                                 numerator.x + r * dv, count, dv, rescale.x[r]);
            }
            if (trace) trace->pv_ns += ns() - t;
        }
        for (I row = qi; row < qj; ++row) {
            const I r = row - qi;
            const double z = denominator.x[r] == 0.0 ? 1.0 : denominator.x[r];
            for (I d = 0; d < dv; ++d) out[row * dv + d] = static_cast<float>(numerator.x[r * dv + d] / z);
        }
    }
    return 0;
}
