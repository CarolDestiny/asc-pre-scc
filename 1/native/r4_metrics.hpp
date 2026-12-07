#pragma once
// Diagnostic build only. Durations across workers are SUMS, not wall time percentages.
#ifdef R4_PROFILE
#include <chrono>
#include <atomic>
namespace r4_metrics {
inline std::atomic<long long> ns[10]{},cycles[64]{},work_ns[64]{},calls[64]{};
struct Worker{ULONG cpu=GetCurrentProcessorNumber(); ULONG64 t0=0; bool ok=QueryThreadCycleTime(GetCurrentThread(),&t0)!=0; std::chrono::steady_clock::time_point start=std::chrono::steady_clock::now();
 ~Worker(){ULONG64 t1; if(cpu>=64 || cpu!=GetCurrentProcessorNumber() || !ok || !QueryThreadCycleTime(GetCurrentThread(),&t1))return;
 cycles[cpu].fetch_add(t1-t0,std::memory_order_relaxed);work_ns[cpu].fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count(),std::memory_order_relaxed);calls[cpu].fetch_add(1,std::memory_order_relaxed);}};
struct Scope{int slot; std::chrono::steady_clock::time_point t=std::chrono::steady_clock::now();
 ~Scope(){ns[slot].fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-t).count(),std::memory_order_relaxed);}};
}
#define R4_TIMER(slot) r4_metrics::Scope timer_##slot{slot}
#define R5_WORKER_CLOCK r4_metrics::Worker r5_worker_clock{}
extern "C" __declspec(dllexport) void r5_read_workers(long long* dest){for(int i=0;i<64;++i){dest[3*i]=r4_metrics::cycles[i].exchange(0);dest[3*i+1]=r4_metrics::work_ns[i].exchange(0);dest[3*i+2]=r4_metrics::calls[i].exchange(0);}}
extern "C" __declspec(dllexport) void r4_read_metrics(long long* dest){for(int i=0;i<10;++i)dest[i]=r4_metrics::ns[i].exchange(0);}
// Same ABI as sdpa_batch. This entry exists only in the diagnostic DLL.
extern "C" __declspec(dllexport) int r4_noop(const View*, const I*, int,int,double,float*,Dgemm) noexcept{return 0;}
#else
#define R4_TIMER(slot) ((void)0)
#define R5_WORKER_CLOCK ((void)0)
#endif
