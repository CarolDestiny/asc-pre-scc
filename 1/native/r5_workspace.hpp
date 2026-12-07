#pragma once
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace r5_workspace {
using I = std::int64_t;

struct Scratch { std::vector<double> qq, pk, vv, acc; };

// Own a fixed number of Slots, e.g. one coordinator slot plus one per pool
// worker. No static thread_local vector/destructor in the -static Windows DLL,
// no map keyed by thread id. Destroy the owner after ALL callbacks/leases have
// finished and before unloading the DLL. Do not copy/move live slots.
class Slot {
    friend class Lease;
    std::atomic_flag busy = ATOMIC_FLAG_INIT;
    Scratch scratch;
public:
    static constexpr std::size_t keep_bytes = 4u << 20;
};

// A nested or concurrent acquisition of the same slot gets private scratch,
// never waits and never resets the outer lease. The limit is on *idle retained
// capacity* per slot, not peak memory required by an active kernel.
// By head: Lease lease(slots[w]); resize/fill lease.get() for each head.
// By query: keep the coordinator's qq/pk/vv lease alive and read-only through
// synchronous pool.run; lease slots[w] INSIDE the callback for private acc.
// Initialize required sizes/values as before; no pointer escapes its lease.
class Lease {
    Slot* slot;
    Scratch local;
public:
    explicit Lease(Slot& s) noexcept
        : slot(s.busy.test_and_set(std::memory_order_acquire) ? nullptr : &s) {}
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
    Scratch& get() noexcept { return slot ? slot->scratch : local; }
    ~Lease() {
        if (!slot) return;
        auto& s = slot->scratch;
        std::size_t left = Slot::keep_bytes / sizeof(double);
        for (auto* v : {&s.qq, &s.pk, &s.vv, &s.acc}) {
            if (v->capacity() > left) std::vector<double>().swap(*v);
            else { left -= v->capacity(); v->clear(); }
        }
        slot->busy.clear(std::memory_order_release);
    }
};

// Build immediately before boundaries(int(tiles), p) in the by-query path,
// using bias = validated_prepared.head(b,h) for THIS head. m and keys are the
// same extents passed to tile(). 'out' is caller-owned; on count fallback it
// is empty and the returned pointer is nullptr. This is a scheduling hint,
// not validation or an instruction to skip compute. Do not cache it by shape.
// Bias is PreparedMask::Bias; the template permits including this header alone.
template<class Bias>
const I* query_prefix(std::vector<I>& out, I m, I keys, bool causal, const Bias& bias) {
    constexpr I max_entries = (1u << 20) / sizeof(I); // <= 1 MiB of entries
    constexpr I max_probes = 16384; // per head: at most 4 bitmap words per probe
    out.clear();
    if (m <= 0 || keys <= 0) return nullptr;
    const I tiles = 1 + (m-1)/4;
    if (tiles >= max_entries) return nullptr;
    const I end = causal ? (std::min)(m, keys) : keys;
    const I blocks = 1 + (end-1)/16;
    const bool key_broadcast = !bias.mask.src.s[3];
    // all_neg_inf can read raw values without lanes: never use that fallback
    // for planning. Reject an expensive bitmap walk before starting one.
    const bool indexed = bias.mask.kind != 0 && bias.mask.kind != 1 &&
        bias.lanes && bias.mask.has_neg_inf && tiles <= max_probes/(key_broadcast ? 1 : blocks);
    if (!indexed && !causal) return nullptr;

    out.resize(static_cast<std::size_t>(tiles+1));
    out[0] = 0;
    for (I u = 0; u < tiles; ++u) {
        const I i = 4*u;
        const int rows = int((std::min)(I(4), m-i));
        const I visible = causal ? (std::min)(keys, i+rows) : keys;
        I cost = 1 + (visible-1)/16;
        if (indexed) {
            if (key_broadcast) {
                if (bias.all_neg_inf(i,rows,0,1)) cost = 0;
            } else {
                for (I j = 0; j < visible; j += 16) {
                    const int count = int((std::min)(I(16), visible-j));
                    if (bias.all_neg_inf(i,rows,j,count)) --cost;
                }
            }
            // Even fully skipped tiles still initialize and write their rows.
            cost = (std::max)(I(1), cost);
        }
        if (cost > (std::numeric_limits<I>::max)() - out[u]) {
            out.clear(); return nullptr;
        }
        out[u+1] = out[u] + cost;
    }
    return out.data();
}
} // namespace r5_workspace
