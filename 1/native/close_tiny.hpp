#pragma once
// Windows x64, same View/sizes/output contract and AVX2/FMA CPU gate as sdpa_batch.
// Include in r5_dispatch.cpp, then BEFORE its sibling selection:
//   int rc = close_tiny::try_batch(a, sz, kind, causal, scale, out);
//   if (rc != close_tiny::miss) return rc;
// A miss must run the ORIGINAL validated batch path, overwriting ALL output.
// Never expose miss to Python, or interpret a PE range miss as invalid input.
#include <windows.h>
#include <xmmintrin.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <climits>
#include <string>

namespace close_tiny {
using I = std::int64_t;
inline constexpr int miss = -1;
using Decode = int (*)(const float*, const float*, const float*, const std::uint8_t*,
                        std::ptrdiff_t, int, double, int, float*);
using Heads = int (*)(const float*, const float*, const float*, const std::uint8_t*,
                       std::ptrdiff_t, std::ptrdiff_t, std::ptrdiff_t, std::ptrdiff_t,
                       int, int, int, int, double, int, float*);
struct Entries { Decode decode{}; Heads heads{}; };

// Resolve the exact checked kernels used by qk12_pe_cv. Never search CWD/PATH.
// First matching call only. Hold the module for process lifetime, as r5_dispatch
// does for its siblings: PE worker code must not be unloaded under a live pool.
inline Entries bind() {
    HMODULE self{};
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                            GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(&bind), &self)) return {};
    std::wstring path(32768, L'\0');
    const DWORD n = GetModuleFileNameW(self, path.data(), DWORD(path.size()));
    if (!n || n >= path.size()) return {};
    path.resize(n);
    const auto sep = path.find_last_of(L"/\\");
    if (sep == path.npos) return {};
    path.resize(sep+1);
    path += L"fused_tiles.dll";
    HMODULE dll = LoadLibraryExW(path.c_str(), nullptr,
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!dll) return {};
    return {reinterpret_cast<Decode>(GetProcAddress(dll,"pe_single_query_checked")),
            reinterpret_cast<Heads>(GetProcAddress(dll,"pe_keys_heads"))};
}

// All operands have 64 float32 features; extents already bounded by try_batch.
// Singleton strides are irrelevant; all other axes must be forward contiguous.
template<class View>
inline bool packed64(const View& v, I b, I h, I rows) {
    return v.data && !(reinterpret_cast<std::uintptr_t>(v.data) % alignof(float)) &&
           v.s[3] == 4 && (rows == 1 || v.s[2] == 256) &&
           (h == 1 || v.s[1] == rows*256) && (b == 1 || v.s[0] == h*rows*256);
}

template<class View>
inline int try_batch(const View* a, const I* sz, int kind, int causal, double scale, float* out) {
    if (kind || causal || sz[4] != 64 || sz[5] != 64) return miss;
    const I b=sz[0], h=sz[1], m=sz[2], n=sz[3];
    const bool decode = b==1 && h==1 && m==1 && n>0 && n<INT_MAX-32;
    const bool heads = m==4 && n==8 && b>0 && h>0 && b<=INT_MAX/h && (b>1 || h>1);
    if (!decode && !heads) return miss;
    if (!std::isfinite(scale) || std::abs(scale)>10.) return 1;
    if (_MM_GET_ROUNDING_MODE()!=_MM_ROUND_NEAREST || !out ||
        !packed64(a[0],b,h,m) || !packed64(a[1],b,h,n) || !packed64(a[2],b,h,n)) return miss;

    static const Entries pe = bind();
    auto q = reinterpret_cast<const float*>(a[0].data);
    auto k = reinterpret_cast<const float*>(a[1].data);
    auto v = reinterpret_cast<const float*>(a[2].data);
    int rc;
    if (decode && pe.decode) rc = pe.decode(q,k,v,nullptr,0,int(n),scale,0,out);
    else if (heads && pe.heads) rc = pe.heads(q,k,v,nullptr,0,0,0,0,int(b),int(h),4,8,scale,0,out);
    else return miss;
    // PE 0 includes both finite outliers and nonfinite values. Late failures
    // (e.g. the last head) can already have written a prefix into out.
    return rc == 1 ? 0 : rc == 0 ? miss : 5;
}
} // namespace close_tiny
