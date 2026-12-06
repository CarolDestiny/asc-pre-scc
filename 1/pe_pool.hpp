#pragma once
#define PE_HAS_QUERY_WEIGHTS 1
// Windows x64, MinGW GCC. First use snapshots the process mask and the calling
// thread's group/mask. Restrict affinity BEFORE first use (including pe_topology).
#include <windows.h>
#include <process.h>
#include <xmmintrin.h>
#include <algorithm>
#include <array>
#include <atomic>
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
struct Unit { int first, count; };
inline constexpr int max_workers = 20;
struct Layout {
    WORD group;
    bool contiguous;
    std::vector<Worker> workers;
    std::vector<Unit> units;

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
        struct Candidate {
            bool e;
            int cache;
            std::vector<int> bits;
            int selected = 0;
        };
        std::vector<Candidate> candidates;
        for (auto core : cores) {
            bool e = core.cls < fastest;
            auto unit = candidates.end();
            if (e && core.cache >= 0)
                unit = std::find_if(candidates.begin(), candidates.end(), [&](const Candidate& c) {
                    return c.e && c.cache == core.cache && c.bits.size() < 4;
                });
            if (unit == candidates.end()) candidates.push_back({e, core.cache, {core.bit}});
            else unit->bits.push_back(core.bit);
        }
        int room = max_workers;
        auto select = [&](Candidate& c) {
            c.selected = (std::min)(room, static_cast<int>(c.bits.size()));
            room -= c.selected;
        };
        int preferred_p = 8, full_clusters = 3;
        for (auto& c : candidates)
            if (!c.e && preferred_p > 0) { select(c); --preferred_p; }
        for (auto& c : candidates)
            if (c.e && c.bits.size() == 4 && full_clusters > 0) { select(c); --full_clusters; }
        // Fill unused places on restricted or non-hybrid machines.
        for (auto& c : candidates) if (!c.e && !c.selected) select(c);
        for (auto& c : candidates) if (c.e && c.bits.size() == 4 && !c.selected) select(c);
        for (auto& c : candidates) if (!c.selected) select(c);
        for (const auto& c : candidates) {
            if (!c.selected) continue;
            int first = static_cast<int>(workers.size()), unit = static_cast<int>(units.size());
            for (int lane = 0; lane < c.selected; ++lane)
                workers.push_back({group * 64 + c.bits[lane], unit, lane, c.e});
            units.push_back({first, c.selected});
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
    std::vector<Slice> boundaries(int n, const int64_t* prefix, int e_percent = 40) const {
        if (n < 0 || e_percent <= 0 || e_percent > 100) throw std::invalid_argument("invalid allocation parameters");
        std::vector<Slice> result(workers.size());
        auto unit_cost = [&](const Unit& u) { return u.count * (workers[u.first].e ? e_percent : 100); };
        int total = 0;
        for (const Unit& u : units) total += unit_cost(u);
        int first = 0, cumulative = 0;
        for (const Unit& u : units) {
            cumulative += unit_cost(u);
            int last = cut(0, n, cumulative, total, prefix), lane_start = first;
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
// Default to the requested C++20 atomic wait. Build with -DPE_ADDRESS_WAIT
// for a controlled comparison using native Windows address-based parking.
#ifdef PE_ADDRESS_WAIT
// MinGW GCC 16.2 (posix) bits/atomic_wait.h selects the mutex/condvar proxy
// for both pointer and bool. Park on each native address instead. Resolve the
// Windows 8+ exports once so existing DLL builds need no synchronization.lib.
struct SlotWait {
    using Wait = BOOL (WINAPI*)(volatile void*, void*, SIZE_T, DWORD);
    using Wake = void (WINAPI*)(void*);
    Wait wait;
    Wake wake;
    SlotWait() {
        auto module = GetModuleHandleW(L"kernelbase.dll");
        if (!module) win_error("GetModuleHandleW(kernelbase)");
        wait = reinterpret_cast<Wait>(GetProcAddress(module, "WaitOnAddress"));
        if (!wait) win_error("GetProcAddress(WaitOnAddress)");
        wake = reinterpret_cast<Wake>(GetProcAddress(module, "WakeByAddressSingle"));
        if (!wake) win_error("GetProcAddress(WakeByAddressSingle)");
    }
    template<class T> void notify(std::atomic<T>& a) const noexcept { wake(&a); }
    template<class T> T changed(std::atomic<T>& address, T old) const noexcept {
        // Win64 MinGW's lock-free scalar atomics have the native representation.
        static_assert(std::atomic<T>::is_always_lock_free && sizeof(address) == sizeof(T));
        T value;
        while ((value = address.load(std::memory_order_acquire)) == old)
            wait(&address, &old, sizeof(old), INFINITE);
        return value;
    }
};
#else
struct SlotWait {
    template<class T> void notify(std::atomic<T>& a) const noexcept { a.notify_one(); }
    template<class T> T changed(std::atomic<T>& a, T old) const noexcept {
        a.wait(old, std::memory_order_acquire);
        return a.load(std::memory_order_acquire);
    }
};
#endif

struct Team {
    Layout layout;
    SlotWait waiter;
    struct Job { void* context; Invoke invoke; unsigned mxcsr; };
    struct alignas(64) Slot {
        std::atomic<void*> mailbox{nullptr};
        std::atomic<bool> ack{false};
        Team* team = nullptr;
        int index = 0;
        HANDLE thread = nullptr;
        DWORD pin_error = 0;
        std::exception_ptr error;
    };
    std::array<Slot, max_workers> slots;
    int local = 0;
    char stop_tag;

    GROUP_AFFINITY affinity(int index) const noexcept {
        GROUP_AFFINITY pin{};
        pin.Group = layout.group;
        pin.Mask = KAFFINITY(1) << (layout.workers[index].cpu % 64);
        return pin;
    }
    void publish(Slot& slot, void* message) noexcept {
        slot.mailbox.store(message, std::memory_order_release);
        waiter.notify(slot.mailbox);
    }
    void send(int index, Job& job) noexcept {
        auto& slot = slots[index];
        slot.ack.store(false, std::memory_order_relaxed);
        publish(slot, &job);
    }
    void acknowledge(Slot& slot) noexcept {
        slot.ack.store(true, std::memory_order_release);
        waiter.notify(slot.ack);
    }
    void join(int index, std::exception_ptr& error) noexcept {
        auto& slot = slots[index];
        waiter.changed(slot.ack, false);
        if (slot.error) {
            if (!error) error = slot.error;
            slot.error = nullptr;
        }
    }
    void execute(int index, Job& job, std::exception_ptr& error) noexcept {
        const auto& w = layout.workers[index];
        const int count = w.lane == 0 ? layout.units[w.unit].count : 1;
        for (int lane = 1; lane < count; ++lane) send(index + lane, job);
        unsigned previous = _mm_getcsr();
        _mm_setcsr(job.mxcsr);
        in_worker() = true;
        try { job.invoke(job.context, index); } catch (...) { error = std::current_exception(); }
        in_worker() = false;
        _mm_setcsr(previous);
        for (int lane = 1; lane < count; ++lane) join(index + lane, error);
    }
    static unsigned __stdcall entry(void* param) {
        auto& slot = *static_cast<Slot*>(param);
        slot.team->loop(slot);
        return 0;
    }
    void loop(Slot& slot) noexcept {
        auto pin = affinity(slot.index);
        if (!SetThreadGroupAffinity(GetCurrentThread(), &pin, nullptr)) slot.pin_error = GetLastError();
        acknowledge(slot);
        for (;;) {
            void* p = waiter.changed(slot.mailbox, static_cast<void*>(nullptr));
            if (p == &stop_tag) break;
            execute(slot.index, *static_cast<Job*>(p), slot.error);
            // The consumer clears its own mailbox before ack. Only its parent
            // can publish again, after acquiring ack, even if &job is reused.
            slot.mailbox.store(nullptr, std::memory_order_relaxed);
            acknowledge(slot);
        }
    }
    void start() {
        const int n = static_cast<int>(layout.workers.size());
        // If the mask contains only E cores, the submitter leads the first L2.
        for (int i = 0; i < n; ++i) if (!layout.workers[i].e) { local = i; break; }
        for (int i = 0; i < n; ++i) {
            if (i == local) continue;
            auto& slot = slots[i];
            slot.team = this;
            slot.index = i;
            auto h = _beginthreadex(nullptr, 0, entry, &slot, 0, nullptr);
            if (!h) throw std::system_error(errno, std::generic_category(), "_beginthreadex");
            slot.thread = reinterpret_cast<HANDLE>(h);
        }
        for (auto& slot : slots) if (slot.thread) {
            waiter.changed(slot.ack, false);
            if (slot.pin_error) win_error("SetThreadGroupAffinity", slot.pin_error);
        }
    }
    ~Team() { // Only from explicit shutdown or rollback of a partial start.
        for (auto& slot : slots) if (slot.thread) publish(slot, &stop_tag);
        for (auto& slot : slots) if (slot.thread) {
            WaitForSingleObject(slot.thread, INFINITE);
            CloseHandle(slot.thread);
        }
    }
    void dispatch(void* object, Invoke fn) {
        Job job{object, fn, _mm_getcsr()};
        std::exception_ptr error;
        auto pin = affinity(local);
        GROUP_AFFINITY previous{};
        if (!SetThreadGroupAffinity(GetCurrentThread(), &pin, &previous)) win_error("pin submitter");
        for (const auto& unit : layout.units) if (unit.first != local) send(unit.first, job);
        execute(local, job, error);
        for (const auto& unit : layout.units) if (unit.first != local) join(unit.first, error);
        if (!SetThreadGroupAffinity(GetCurrentThread(), &previous, nullptr)) win_error("restore submitter affinity");
        if (error) std::rethrow_exception(error);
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
    bool has_eight_p_three_e_clusters() const {
        detail::Lock lock(meta_); check();
        const auto& layout=team_->layout;
        if (layout.workers.size()!=20 || layout.units.size()!=11) return false;
        int clusters=0;
        for (const auto& unit : layout.units) {
            if (layout.workers[unit.first].e) {
                if (unit.count!=4) return false;
                ++clusters;
            }
        }
        return clusters==3;
    }
    std::vector<Slice> boundaries(int n, const int64_t* prefix = nullptr, int e_percent = 40) const {
        detail::Lock lock(meta_); check();
        return team_->layout.boundaries(n, prefix, e_percent);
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
