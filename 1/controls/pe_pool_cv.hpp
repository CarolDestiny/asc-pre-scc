#pragma once
// Windows x64, MinGW GCC. First use snapshots the process mask and the calling
// thread's group/mask. Restrict affinity BEFORE first use (including pe_topology).
#include <windows.h>
#include <process.h>
#include <xmmintrin.h>
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <system_error>
#include <vector>

namespace pe {
struct Slice { int begin, end, step; };
namespace detail {
struct Lock {
    SRWLOCK& m;
    explicit Lock(SRWLOCK& m) : m(m) { AcquireSRWLockExclusive(&m); }
    ~Lock() { ReleaseSRWLockExclusive(&m); }
    Lock(const Lock&) = delete;
};
inline void win_error(const char* api, DWORD code = GetLastError()) {
    throw std::system_error(static_cast<int>(code), std::system_category(), api);
}
template<class F> void records(LOGICAL_PROCESSOR_RELATIONSHIP kind, F visit) {
    using Record = SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX;
    std::vector<unsigned char> buf;
    DWORD bytes = 0;
    while (!GetLogicalProcessorInformationEx(kind, reinterpret_cast<Record*>(buf.data()), &bytes)) {
        if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || bytes <= buf.size())
            win_error("GetLogicalProcessorInformationEx");
        buf.resize(bytes);
    }
    for (DWORD off = 0; off < bytes;) {
        const auto& r = *reinterpret_cast<const Record*>(buf.data() + off);
        if (!r.Size || r.Size > bytes - off) throw std::runtime_error("invalid topology record");
        visit(r);
        off += r.Size;
    }
}
struct Worker { int cpu, unit, lane; bool e; };
struct Unit { int first, count, weight; };
struct Layout {
    WORD group;
    bool contiguous;
    std::vector<Worker> workers;
    std::vector<Unit> units;
    int weight = 0;

    // Cold discovery code. MinGW GCC 16's AVX2 SLP pass can spill a packed
    // capture to a 32-byte-aligned stack slot on a merely 16-byte Win64 stack.
    __attribute__((target("prefer-vector-width=128"), noinline)) Layout() {
        const char* mode = std::getenv("PE_LAYOUT");
        contiguous = mode && std::strcmp(mode, "contiguous") == 0;
        GROUP_AFFINITY caller{};
        DWORD_PTR process, system;
        if (!GetThreadGroupAffinity(GetCurrentThread(), &caller)) win_error("GetThreadGroupAffinity");
        if (!GetProcessAffinityMask(GetCurrentProcess(), &process, &system)) win_error("GetProcessAffinityMask");
        group = caller.Group;
        // A zero process mask denotes a multi-group process, not an empty set.
        const KAFFINITY allowed = caller.Mask & (process ? process : ~KAFFINITY(0));
        struct Core { int bit, cls, cache; };
        std::vector<Core> cores;
        int fastest = 0;
        records(RelationProcessorCore, [&](const auto& r) {
            const auto& p = r.Processor;
            fastest = (std::max)(fastest, int(p.EfficiencyClass)); // even when P cores are excluded
            for (int i = 0; i < p.GroupCount; ++i) {
                const auto& g = p.GroupMask[i];
                const auto bits = allowed & g.Mask;
                if (g.Group == group && bits) {
                    cores.push_back({__builtin_ctzll(bits), p.EfficiencyClass, -1});
                    break; // exactly one allowed SMT sibling per physical core
                }
            }
        });
        if (cores.empty()) throw std::runtime_error("no allowed physical core");
        int cache_id = 0;
        records(RelationCache, [&](const auto& r) {
            const auto& c = r.Cache;
            if (c.Level != 2 || (c.Type != CacheUnified && c.Type != CacheData)) return;
            // Older Windows supplied only GroupMask and left GroupCount zero.
            for (int i = 0; i < (std::max)(1, int(c.GroupCount)); ++i) {
                const auto& g = c.GroupMasks[i];
                if (g.Group == group) for (auto& core : cores)
                    if (g.Mask & (KAFFINITY(1) << core.bit)) core.cache = cache_id;
            }
            ++cache_id;
        });
        // Ascending CPU within each cluster, ordered by its first allowed CPU.
        std::sort(cores.begin(), cores.end(), [](Core a, Core b) { return a.bit < b.bit; });
        std::vector<bool> used(cores.size());
        for (size_t i = 0; i < cores.size(); ++i) {
            if (used[i]) continue;
            bool e = cores[i].cls < fastest;
            int first = static_cast<int>(workers.size());
            int unit = static_cast<int>(units.size());
            for (size_t j = i; j < cores.size(); ++j) {
                if (j != i && !(e && cores[j].cls < fastest && cores[i].cache >= 0 &&
                                cores[j].cache == cores[i].cache)) continue;
                int lane = static_cast<int>(workers.size()) - first;
                workers.push_back({group * 64 + cores[j].bit, unit, lane, e});
                used[j] = true;
            }
            int count = static_cast<int>(workers.size()) - first;
            int w = count * (e ? 2 : 5); // exact integer ratio 0.4:1
            units.push_back({first, count, w});
            weight += w;
        }
    }

    // prefix, if present, is a nondecreasing cumulative cost of length n+1.
    // Choose the closest cumulative-cost boundary; partition zero cost by count.
    static int cut(int lo, int hi, int part, int total, const int64_t* prefix) {
        if (part == total) return hi;
        if (!part) return lo;
        if (!prefix || prefix[hi] == prefix[lo])
            return lo + int((int64_t(hi-lo) * part + total/2) / total);
        auto scaled = [&](int i) { return (__int128(prefix[i]) - prefix[lo]) * total; };
        const auto target = (__int128(prefix[hi]) - prefix[lo]) * part;
        int a = lo, b = hi;
        while (a < b) {
            int m = a + (b-a)/2;
            if (scaled(m) < target) a = m+1; else b = m;
        }
        return a > lo && target-scaled(a-1) < scaled(a)-target ? a-1 : a;
    }
    std::vector<Slice> boundaries(int n, const int64_t* prefix) const {
        if (n < 0) throw std::invalid_argument("negative iteration count");
        std::vector<Slice> result(workers.size());
        int first = 0, cumulative = 0;
        for (const Unit& u : units) {
            cumulative += u.weight;
            int last = cut(0, n, cumulative, weight, prefix), lane_start = first;
            for (int lane = 0; lane < u.count; ++lane) {
                auto& s = result[u.first + lane];
                if (contiguous) {
                    int next = cut(first, last, lane+1, u.count, prefix);
                    s = {lane_start, next, 1};
                    lane_start = next;
                } else {
                    s = {first + (std::min)(lane, last-first), last, u.count};
                }
            }
            first = last;
        }
        return result;
    }
};

inline bool& in_worker() { static thread_local bool active = false; return active; }
using Invoke = void (*)(void*, int);
struct Team {
    Layout layout;
    struct Arg { Team* self; int index; };
    std::vector<Arg> args;
    std::vector<HANDLE> threads;
    SRWLOCK m = SRWLOCK_INIT;
    CONDITION_VARIABLE work = CONDITION_VARIABLE_INIT, done = CONDITION_VARIABLE_INIT;
    bool stop = false;
    uint64_t generation = 0;
    int ready = 0, remaining = 0;
    DWORD pin_error = 0;
    Invoke invoke = nullptr;
    void* context = nullptr;
    unsigned mxcsr = 0;
    std::exception_ptr error;

    static unsigned __stdcall entry(void* param) {
        const auto& arg = *static_cast<Arg*>(param);
        arg.self->loop(arg.index);
        return 0;
    }
    void loop(int index) {
        GROUP_AFFINITY pin{};
        pin.Group = layout.group;
        pin.Mask = KAFFINITY(1) << (layout.workers[index].cpu % 64);
        DWORD failure = SetThreadGroupAffinity(GetCurrentThread(), &pin, nullptr) ? 0 : GetLastError();
        in_worker() = true;
        AcquireSRWLockExclusive(&m);
        if (failure) pin_error = failure;
        ++ready;
        WakeConditionVariable(&done);
        uint64_t seen = 0;
        while (true) {
            while (!stop && generation == seen) SleepConditionVariableSRW(&work, &m, INFINITE, 0);
            if (stop) break;
            seen = generation;
            ReleaseSRWLockExclusive(&m);
            // The submitter owns these fields and the callback until remaining == 0.
            unsigned previous = _mm_getcsr();
            _mm_setcsr(mxcsr);
            std::exception_ptr thrown;
            try { invoke(context, index); } catch (...) { thrown = std::current_exception(); }
            _mm_setcsr(previous);
            AcquireSRWLockExclusive(&m);
            if (thrown && !error) error = thrown;
            if (--remaining == 0) WakeConditionVariable(&done);
        }
        ReleaseSRWLockExclusive(&m);
        in_worker() = false;
    }
    void start() {
        const int n = static_cast<int>(layout.workers.size());
        args.resize(n);
        threads.reserve(n);
        for (int i = 0; i < n; ++i) {
            args[i] = {this, i};
            auto h = _beginthreadex(nullptr, 0, entry, &args[i], 0, nullptr);
            if (!h) throw std::system_error(errno, std::generic_category(), "_beginthreadex");
            threads.push_back(reinterpret_cast<HANDLE>(h));
        }
        Lock lock(m);
        while (ready != n) SleepConditionVariableSRW(&done, &m, INFINITE, 0);
        if (pin_error) win_error("SetThreadGroupAffinity", pin_error);
    }
    ~Team() { // Only from explicit shutdown or rollback of a partial start.
        { Lock lock(m); stop = true; WakeAllConditionVariable(&work); }
        for (auto h : threads) { WaitForSingleObject(h, INFINITE); CloseHandle(h); }
    }
    void dispatch(void* object, Invoke fn) {
        Lock lock(m);
        remaining = static_cast<int>(threads.size());
        context = object;
        invoke = fn;
        mxcsr = _mm_getcsr();
        ++generation;
        WakeAllConditionVariable(&work);
        while (remaining) SleepConditionVariableSRW(&done, &m, INFINITE, 0);
        context = nullptr;
        invoke = nullptr;
        auto thrown = std::move(error);
        error = nullptr;
        if (thrown) std::rethrow_exception(thrown);
    }
};
} // namespace detail

class Pool {
    // submit_ serializes dispatch and shutdown; metadata queries also work INSIDE callbacks.
    mutable SRWLOCK meta_ = SRWLOCK_INIT;
    SRWLOCK submit_ = SRWLOCK_INIT;
    detail::Team* team_ = nullptr;
    bool closed_ = false;
    Pool() = default;
    static Pool& instance() { static Pool p; return p; } // trivially destructible: no DLL detach join
    void check() const { if (!team_) throw std::logic_error("pool shut down"); }
    friend Pool& pool();
public:
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;
    int size() const {
        detail::Lock lock(meta_); check();
        return static_cast<int>(team_->layout.workers.size());
    }
    std::vector<Slice> boundaries(int n, const int64_t* prefix = nullptr) const {
        detail::Lock lock(meta_); check();
        return team_->layout.boundaries(n, prefix);
    }
    template<class F> void run(F&& f) {
        if (detail::in_worker()) throw std::logic_error("recursive pool dispatch");
        detail::Lock lock(submit_); check();
        auto call = [&](int i) { f(i); };
        team_->dispatch(&call, [](void* p, int i) { (*static_cast<decltype(call)*>(p))(i); });
    }
    int topology(int* data, int capacity) const {
        detail::Lock lock(meta_); check();
        const auto& workers = team_->layout.workers;
        const int n = static_cast<int>(workers.size());
        if (!data) return capacity == 0 ? n : -1;
        if (capacity < 4*n) return -1;
        for (const auto& w : workers) {
            *data++ = w.cpu; *data++ = w.unit; *data++ = w.lane; *data++ = w.e;
        }
        return n;
    }
    static void shutdown() {
        if (detail::in_worker()) throw std::logic_error("shutdown from pool worker");
        auto& p = instance();
        detail::Lock submit(p.submit_);
        detail::Team* old;
        {
            detail::Lock meta(p.meta_);
            p.closed_ = true;
            old = p.team_; p.team_ = nullptr;
        }
        delete old;
    }
};
inline Pool& pool() {
    auto& p = Pool::instance();
    detail::Lock lock(p.meta_);
    if (p.closed_) throw std::logic_error("pool shut down");
    if (!p.team_) {
        auto team = std::make_unique<detail::Team>();
        team->start(); // publishes only after all affinity calls succeed; failure is retryable
        p.team_ = team.release();
    }
    return p;
}
} // namespace pe

// capacity is in ints. (nullptr,0) queries the count; short buffers are untouched.
// CPU id is 64 * processor group + group-local logical processor number.
extern "C" __declspec(dllexport) __attribute__((used)) inline int pe_topology(int* data, int capacity) noexcept {
    try { return pe::pool().topology(data, capacity); } catch (...) { return -1; }
}
// Terminal and idempotent. Call BEFORE FreeLibrary, outside DllMain, after stopping
// new external calls. At process exit the OS reclaims workers without a loader-lock join.
extern "C" __declspec(dllexport) __attribute__((used)) inline int pe_shutdown() noexcept {
    try { pe::Pool::shutdown(); return 0; } catch (...) { return -1; }
}
