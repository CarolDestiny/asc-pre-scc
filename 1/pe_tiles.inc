// Include after pe.cpp in the CV adapter TU. PE_TILE_SHAPE selects QxK:
// 256x256 (default), 128x128, or 512x256. The last shape has partial Q bands.
namespace pe_tiles {
struct Tile {
    int first_q, end_q, first_k;
    std::vector<Row> rows;  // allocated and first touched by this tile's worker
};

// A worker traverses tiles in key-column order. Reuse its K/V packs for
// identical mask bytes even when the next tile starts at a different phase.
struct Column {
    const uint8_t* patterns[8]{};
    pe_query_detail::Class packs[8];

    const pe_query_detail::Class& get(const uint8_t* pattern, int width, int slot,
                                      const float* k, const float* v) {
        for (int c = 0; c < 8; ++c) {
            if (!patterns[c]) { slot = c; break; }
            if (!std::memcmp(patterns[c], pattern, width)) return packs[c];
        }
        patterns[slot] = pattern;
        auto& pack = packs[slot];
        pack.selected.clear();
        for (int j = 0; j < width; ++j) if (pattern[j]) pack.selected.push_back(j);
        const int padded = (int(pack.selected.size()) + 15) / 16 * 16;
        if (padded > (pack.count + 15) / 16 * 16) {
            pack.keys.reset(new double[padded * 64]);
            pack.values.reset(new float[padded * 64]);
        }
        pack.count = int(pack.selected.size());
        for (int j = 0; j < padded; j += 16) pe_query_detail::pack(k, v, pack, j, true);
        return pack;
    }
};

// compressed_rows normalizes and casts to float. Keep its two-query kernel
// and return the FP64 maximum, denominator and numerator for the caller.
template<bool Nearest>
static void compute_class(Tile& tile, const pe_query_detail::Class& pack,
                          const float* q, int first, int period, double scale) {
#ifdef PE_PANEL_TILE_CONTROL
    if (std::getenv("PE_TILE_PANEL")) {
        using namespace pe_query_detail;
        std::vector<Pair> pairs;
        int seen=0;
        for (int i=first; i<tile.end_q; i+=2*period) {
            Pair p{0,i,i+period<tile.end_q ? 2 : 1,{0,0}};
            for (int h=0; h<p.rows; ++h) {
                while (seen<pack.count && pack.selected[seen]<=i+h*period-tile.first_k) ++seen;
                p.limits[h]=seen;
            }
            pairs.push_back(p);
        }
        panel_pairs<Nearest>(q,nullptr,&pack,pairs,{0,int(pairs.size()),1},period,8,128,scale,
                             tile.rows.data(),tile.first_q);
        return;
    }
#endif
    int seen = 0;
    for (int i = first; i < tile.end_q; i += 2 * period) {
        const int other = i + period < tile.end_q ? i + period : i;
        int limits[2];
        for (int h = 0; h < 2; ++h) {
            const int last = (h ? other : i) - tile.first_k;
            while (seen < pack.count && pack.selected[seen] <= last) ++seen;
            limits[h] = seen;
        }
        if (!seen) continue;
        alignas(32) double query[128];
        pe_query_detail::widen(q + i * 64, query);
        pe_query_detail::widen(q + other * 64, query + 64);
        Row pair[2];
        for (int j = 0; j < seen; j += 16) {
            Vec dots[2][4];
            dot12<true>(query, pack.keys.get() + j * 64, dots);
            const float* values = pack.values.get() + j * 64;
            if (j + 16 <= limits[0]) {
                consume_pair16<Nearest, true>(pair, dots, values, nullptr, 0, scale, true);
            } else {
                unsigned bits[2][8]{};
                for (int h = 0; h < 2; ++h) for (int g = 0; g < 4; ++g)
                    bits[h][g] = (1u << std::clamp(limits[h] - j - 4*g, 0, 4)) - 1;
                consume_pair16<Nearest>(pair, dots, values, bits, 0, scale, true);
            }
        }
        tile.rows[i - tile.first_q] = pair[0];
        if (other != i) tile.rows[other - tile.first_q] = pair[1];
    }
}

static bool compute(Tile& tile, Column& column, int width, const float* q,
                    const float* k, const float* v, const uint8_t* mask,
                    ptrdiff_t stride, double scale) {
    if (!pe_in_range(q + tile.first_q * 64, (tile.end_q - tile.first_q) * 64)) return false;
    // Drop the exceptional first row only if every mask byte in this tile's
    // row zero is false. Use the actual first remaining row as the phase origin.
    int first = tile.first_q;
    const uint8_t* base = mask + first * stride + tile.first_k;
    if (!first && std::none_of(base, base + width, [](uint8_t x) { return x != 0; })) {
        ++first;
        base += stride;
    }
    const int period = mask_period(base, stride, tile.end_q - first, width);
    if (!period) return false;
    tile.rows.resize(tile.end_q - tile.first_q);
    const bool nearest = _MM_GET_ROUNDING_MODE() == _MM_ROUND_NEAREST;
    for (int c = 0; c < period; ++c) {
        const auto& pack = column.get(base + c * stride, width, c, k, v);
        if (!pack.count) continue;
        if (nearest) compute_class<true>(tile, pack, q, first + c, period, scale);
        else compute_class<false>(tile, pack, q, first + c, period, scale);
    }
    return true;
}

static LONGLONG ticks() {
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return t.QuadPart;
}
} // namespace pe_tiles

extern "C" __declspec(dllexport) int __cdecl pe_tile_square(const float* q, const float* k,
        const float* v, const uint8_t* mask, ptrdiff_t row_stride, int length,
        double scale, float* out, double* timing_optional) noexcept {
    using namespace pe_tiles;
    try {
        if (timing_optional) std::fill_n(timing_optional, 3, 0.0);
        if (length != 2048 || !q || !k || !v || !mask || !out || !(std::fabs(scale) <= 10)) return 0;
        // Broadcast or non-overlapping byte rows (either direction), unit key stride.
        constexpr ptrdiff_t max_stride = (PTRDIFF_MAX - 2047) / 2047;
        if ((row_stride && row_stride > -length && row_stride < length) ||
            row_stride > max_stride || row_stride < -max_stride) return 0;
        LONGLONG started = 0, planned = 0, completed = 0;
        double ms_per_tick = 0;
        if (timing_optional) {
            LARGE_INTEGER frequency;
            if (!QueryPerformanceFrequency(&frequency)) return -1;
            ms_per_tick = 1000.0 / frequency.QuadPart;
            started = ticks();
        }
        int height = 256, width = 256;
        if (const char* shape = std::getenv("PE_TILE_SHAPE")) {
            if (!std::strcmp(shape, "128x128")) height = width = 128;
            else if (!std::strcmp(shape, "512x256")) height = 512;
            else if (std::strcmp(shape, "256x256")) return 0;
        }
        auto& pool = pe::pool();
        std::vector<Tile> tiles;
        std::vector<int64_t> prefix{0};
        std::vector<std::vector<int>> bands(length / height);
        for (int col = 0; col < length; col += width) {
            for (int band = col / height; band < length / height; ++band) {
                const int first = std::max(band * height, col), end = (band + 1) * height;
                const int ramp = std::clamp(col + width - first, 0, end - first);
                const int64_t cost = (end - first) * width - ramp * (ramp - 1) / 2;
                bands[band].push_back(int(tiles.size()));
                tiles.push_back({first, end, col, {}});
                prefix.push_back(prefix.back() + cost);
            }
        }
        // The pool cuts this key-major stream by cumulative cost and P/E weight.
        // Lanes of one L2 unit share a neighboring range of tile IDs.
        auto slices = pool.boundaries(int(tiles.size()), prefix.data());
        std::atomic<bool> valid{true};
        if (timing_optional) planned = ticks();
        pool.run([&](int worker) {
            Column column;
            int previous = -1;
            const auto s = slices[worker];
            for (int id = s.begin; id < s.end; id += s.step) {
                auto& t = tiles[id];
                const float* keys = k + t.first_k * 64;
                const float* values = v + t.first_k * 64;
                if (t.first_k != previous) {
                    // Includes future/disabled keys. Every column has a diagonal
                    // tile, and column zero covers all Q, even for an empty mask.
                    if (!pe_in_range(keys, width * 64) || !pe_in_range(values, width * 64)) {
                        valid.store(false, std::memory_order_relaxed);
                        return;
                    }
                    std::fill_n(column.patterns, 8, nullptr);
                    previous = t.first_k;
                }
                if (!compute(t, column, width, q, keys, values, mask, row_stride, scale)) {
                    valid.store(false, std::memory_order_relaxed);
                    return;
                }
            }
        });
        if (timing_optional) {
            completed = ticks();
            timing_optional[0] = (planned - started) * ms_per_tick;
            timing_optional[1] = (completed - planned) * ms_per_tick;
        }
        if (!valid.load(std::memory_order_relaxed)) return 0;
        for (int i = 0; i < length; ++i) {
            const auto& ids = bands[i / height];
            Row merged;
            for (int id : ids) {
                const auto& t = tiles[id];
                if (i < t.first_q) break;
                merged.maximum = std::max(merged.maximum, t.rows[i - t.first_q].maximum);
            }
            for (int id : ids) {
                const auto& t = tiles[id];
                if (i < t.first_q) break;
                const Row& part = t.rows[i - t.first_q];
                if (!part.sum) continue;
                const double factor = std::exp(part.maximum - merged.maximum);
                merged.sum += part.sum * factor;
                for (int d = 0; d < 64; d += 4) {
                    Vec a = _mm256_load_pd(merged.value + d);
                    _mm256_store_pd(merged.value + d, _mm256_fmadd_pd(
                        splat(factor), _mm256_load_pd(part.value + d), a));
                }
            }
            store_normalized_row(merged, out + i * 64);
        }
        if (timing_optional) timing_optional[2] = (ticks() - completed) * ms_per_tick;
        return 1;
    } catch (...) { return -1; }
}
