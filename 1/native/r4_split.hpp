#pragma once
// Include in batch.cpp after finite_rows (e.g. immediately before sdpa_batch).
// After scale and PreparedMask::validate, before ANY fast path, pack or pool.run:
//   if (r4_split::preferred(sizes))
//       return r4_split::batch(a, sizes, prepared, causal != 0, scale, out);
// Same host contract as sdpa_batch: positive, addressable FP32 views, disjoint
// contiguous FP32 output, caller catches allocation/pool exceptions (4/5).
#include <algorithm>
#include <atomic>
#include <cmath>
#include <immintrin.h>
#include <limits>
#include <new>
#include <vector>

namespace r4_split {
// Conservative dispatch policy, not correctness limits. No width/stride/mask gate.
inline bool preferred(const I* sizes) {
    return sizes[2] >= 1 && sizes[2] <= 8 && sizes[3] >= 512;
}

namespace detail {
constexpr double empty = -std::numeric_limits<double>::infinity();
struct State { double maximum = empty, sum = 0.; }; // numerator stored separately

inline __m256d widen4(const char* p) {
    return _mm256_cvtps_pd(_mm_loadu_ps(reinterpret_cast<const float*>(p)));
}
inline double dot(const char* q, I qs, const char* k, I ks, I d) {
    I t = 0;
    double s = 0.;
    if (qs == 4 && ks == 4) {
        __m256d acc = _mm256_setzero_pd();
        for (; t <= d-4; t += 4)
            acc = _mm256_fmadd_pd(widen4(q+4*t), widen4(k+4*t), acc);
        __m128d pair = _mm_add_pd(_mm256_castpd256_pd128(acc), _mm256_extractf128_pd(acc,1));
        s = _mm_cvtsd_f64(_mm_add_sd(pair, _mm_unpackhi_pd(pair,pair)));
    }
    for (; t < d; ++t) s += double(read_at<float>(q+t*qs)) * read_at<float>(k+t*ks);
    return s;
}
inline void add_value(double* acc, double w, const char* v, I stride, I dv) {
    I t = 0;
    if (stride == 4) {
        const __m256d weight = _mm256_set1_pd(w);
        for (; t <= dv-4; t += 4)
            _mm256_storeu_pd(acc+t, _mm256_fmadd_pd(weight, widen4(v+4*t), _mm256_loadu_pd(acc+t)));
    }
    for (; t < dv; ++t) acc[t] += w * read_at<float>(v+t*stride);
}

// Only the true [begin,end) prefix of this query participates. The 32-slot
// buffer bounds the working set, not the number of QK/exp/PV operations.
inline void row(const View* a, const char* q, const char* k, const char* v,
                const PreparedMask::Bias& bias, I i, I begin, I end, I d, I dv,
                double scale, State& state, double* acc) {
    state = {};
    std::fill_n(acc, dv, 0.);
    for (I j = begin; j < end;) {
        double score[32];
        int count = int(std::min<I>(32, end-j));
        double next = state.maximum;
        for (int l = 0; l < count; ++l) {
            double b = bias.mask.kind ? bias(i,j+l) : 0.;
            score[l] = b == empty ? empty : dot(q,a[0].s[3],k+(j+l)*a[1].s[2],a[1].s[3],d)*scale+b;
            next = std::max(next,score[l]);
        }
        if (next != empty) {
            if (next != state.maximum && state.sum != 0.) {
                double c = std::exp(state.maximum-next);
                state.sum *= c;
                for (I t = 0; t < dv; ++t) acc[t] *= c;
            }
            state.maximum = next;
            for (int l = 0; l < count; ++l) if (score[l] != empty) {
                double w = std::exp(score[l]-next);
                state.sum += w;
                add_value(acc,w,v+(j+l)*a[2].s[2],a[2].s[3],dv);
            }
        }
        j += count;
    }
}

// Merge disjoint key partitions in key order. All partial numerators and
// denominators must refer to the SAME maximum before adding; never average
// locally normalized outputs. Empty partitions are the identity.
inline void finish(const State* states, double* values, I m, I dv, I parts, float* dst) {
    for (I i = 0; i < m; ++i, dst += dv) {
        double mx = empty;
        for (I p = 0; p < parts; ++p) mx = std::max(mx,states[p*m+i].maximum);
        if (mx == empty) { std::fill_n(dst,dv,0.f); continue; }
        double total = 0.;
        double* acc = values+i*dv; // consume partition zero's numerator in place
        for (I p = 0; p < parts; ++p) {
            const State& s = states[p*m+i];
            if (s.sum == 0.) continue;
            double c = s.maximum == mx ? 1. : std::exp(s.maximum-mx);
            total += s.sum*c;
            if (p == 0) {
                if (c != 1.) for (I t = 0; t < dv; ++t) acc[t] *= c;
            } else {
                const double* from = values+(p*m+i)*dv;
                for (I t = 0; t < dv; ++t) acc[t] += from[t]*c;
            }
        }
        for (I t = 0; t < dv; ++t) dst[t] = float(acc[t]/total);
    }
}
} // namespace detail

inline int batch(const View* a, const I* sizes, const PreparedMask& mask,
                 bool causal, double scale, float* out) {
    const I h = sizes[1], heads = sizes[0]*h, m = sizes[2], n = sizes[3];
    const I d = sizes[4], dv = sizes[5];
    auto& pool = pe::pool();
    const I workers = pool.size(), wave = std::min(workers,heads);
    // Enough heads already => one task per head. Otherwise expose key shards
    // without materialising a batch-sized array of scores or partial outputs.
    const I parts = std::min(1+(n-1)/128, 1+(workers-1)/wave);
    const I slots = wave*parts;
    if (m > I(std::vector<detail::State>().max_size())/slots ||
        dv > I(std::vector<double>().max_size())/slots/m) throw std::bad_alloc();
    std::vector<detail::State> states(slots*m);
    std::vector<double> values(slots*m*dv);
    std::atomic<bool> invalid{false};
    for (I first = 0; first < heads;) {
        I count = std::min(wave,heads-first);
        auto slices = pool.boundaries(int(count*parts),nullptr);
        pool.run([&](int w) {
            auto s = slices[w];
            for (I id = s.begin; id < s.end; id += s.step) {
                I p = id%parts, head = first+id/parts;
                auto ptr = [&](int t) { return a[t].data+(head/h)*a[t].s[0]+(head%h)*a[t].s[1]; };
                const char *q = ptr(0), *k = ptr(1), *v = ptr(2);
                // Partition the physical N, not the visible prefix. All K/V
                // rows are validated once even when their probabilities are zero.
                I chunk = n/parts, rem = n%parts;
                I lo = p*chunk+std::min(p,rem), hi = lo+chunk+(p<rem);
                if (!finite_rows(q,a[0],0,m,d) || !finite_rows(k,a[1],lo,hi,d) ||
                    !finite_rows(v,a[2],lo,hi,dv)) {
                    invalid.store(true,std::memory_order_relaxed); continue;
                }
                auto bias = mask.head(head/h,head%h);
                auto* st = states.data()+id*m;
                auto* acc = values.data()+id*m*dv;
                for (I i = 0; i < m; ++i)
                    detail::row(a,q+i*a[0].s[2],k,v,bias,i,lo,causal ? std::min(hi,i+1) : hi,
                                d,dv,scale,st[i],acc+i*dv);
                if (parts == 1) detail::finish(st,acc,m,dv,1,out+head*m*dv);
            }
        });
        if (invalid.load(std::memory_order_relaxed)) return 2;
        if (parts != 1) for (I j = 0; j < count; ++j)
            detail::finish(states.data()+j*parts*m,values.data()+j*parts*m*dv,
                           m,dv,parts,out+(first+j)*m*dv);
        first += count;
    }
    return 0;
}
} // namespace r4_split
