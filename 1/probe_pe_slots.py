"""Time entry to real worker callbacks on the same 20 cores for both schedulers.
The clock starts immediately before Pool::run submits the stage. One caller only.
"""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from time import perf_counter_ns

from probe_pe_broadcast import SOURCES, patch

ROOT = Path(__file__).resolve().parent
INSTRUMENT = r'''
struct alignas(64) WorkerTimes { long long started, ended; };
struct StageTimes { long long submit, returned; WorkerTimes workers[20]; };
static StageTimes timings[3];
static long long now() { LARGE_INTEGER stamp; QueryPerformanceCounter(&stamp); return stamp.QuadPart; }
template<class F> static void timed_workers(int stage, pe::Pool& pool, F&& body) {
    auto& t = timings[stage];
    t.submit = now();
    pool.run([&](int w){
        t.workers[w].started = now();
        body(w);
        t.workers[w].ended = now();
    });
    t.returned = now();
}
extern "C" __declspec(dllexport) long long pe_times(long long* out) {
    for (const auto& t: timings) {
        *out++ = t.submit; *out++ = t.returned;
        for (const auto& w: t.workers) { *out++=w.started; *out++=w.ended; }
    }
    LARGE_INTEGER hz; QueryPerformanceFrequency(&hz); return hz.QuadPart;
}
'''


def build(folder, header):
    folder.mkdir()
    for name in SOURCES:
        shutil.copyfile(ROOT/name if name!='pe_pool.hpp' else header, folder/name)
    path=folder/'pe.cpp'; src=patch(path.read_text(),'pool.run([&](int w){','timed_workers(0,pool,[&](int w){');path.write_text(patch(src,'#include "pe_queries.inc"',INSTRUMENT+'\n#include "pe_queries.inc"'))
    path=folder/'pe_queries.inc';src=path.read_text(); marker='pool.run([&](int w){';assert src.count(marker)==2
    path.write_text(src.replace(marker,'timed_workers(1,pool,[&](int w){',1).replace(marker,'timed_workers(2,pool,[&](int w){',1))
    dll=folder/'trace.dll'
    subprocess.run(['g++','-std=c++20','-O3','-mavx2','-mfma','-mstackrealign','-shared','-pthread','-static','-Wno-ignored-attributes',str(folder/'pe.cpp'),'-o',str(dll),'-lsynchronization'],check=True)
    return dll


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if args.output.exists(): parser.error('choose a new output path')
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',SDPA_KERNEL='qk12_pe',PE_LAYOUT='interleaved')
    import numpy as np
    import candidate,bench_sdpa
    from bench_pe import Affinity
    temp=Path(tempfile.mkdtemp(prefix='pe20_trace_'))
    headers={'cv':ROOT/'controls/pe_pool_cv.hpp','slots':ROOT/'pe_pool.hpp'}
    binaries={k:build(temp/k,v) for k,v in headers.items()}
    affinity=Affinity(); mask20=(1<<20)-1
    if affinity.masks()[0]&mask20!=mask20 or not affinity.process(-1,mask20): raise RuntimeError('requires CPUs 0..19 on target machine')
    original=candidate._pe_library; prod=original(); libs={k:C.CDLL(str(binary)) for k,binary in binaries.items()}; samples=[]
    buf=(C.c_longlong*(3*42))(); topology=None
    try:
        for lib in libs.values():
            for fn in ('pe_validate','pe_queries','pe_topology','pe_shutdown'):getattr(lib,fn).argtypes=getattr(prod,fn).argtypes
            a=(C.c_int*80)();assert lib.pe_topology(a,len(a))==20
            if topology is not None: assert topology==list(a)
            topology=list(a);lib.pe_times.argtypes=[C.POINTER(C.c_longlong)];lib.pe_times.restype=C.c_longlong
        mask=bench_sdpa.generate_mask(np,2048,2048,'boolean',42)
        for i in range(66):
            arrays=bench_sdpa.generate_inputs(np,7600+i,(1,1,2048,2048,64,64));results={};round_data={}
            for k in (('cv','slots') if i%2==0 else ('slots','cv')):
                lib=libs[k];candidate._pe_library=lambda:lib
                t=perf_counter_ns();results[k]=candidate.sdpa(*arrays,attn_mask=mask,is_causal=True); ns=perf_counter_ns()-t; hz=lib.pe_times(buf)
                stamps=np.array(buf).reshape(3,42)
                for row in stamps:
                    start,end=row[2:].reshape(20,2).T;assert np.all(row[0]<=start) and np.all(start<=end) and np.all(end<=row[1])
                round_data[k]=dict(ns=ns,stages=stamps.tolist())
            assert np.array_equal(results['cv'].view('u4'),results['slots'].view('u4'))
            if i>=6:samples.append(round_data)
    finally:
        candidate._pe_library=original
        for lib in libs.values():lib.pe_shutdown()
    summary={}
    for k in libs:
        s=np.array([v[k]['stages'] for v in samples]); last_start_us=(s[:,:,2::2].max(axis=2)-s[:,:,0])*1e6/hz
        span_us=(s[:,:,1]-s[:,:,0])*1e6/hz
        summary[k]=dict(median_last_callback_start_us=np.median(last_start_us,axis=0).tolist(),p95_last_callback_start_us=np.percentile(last_start_us,95,axis=0).tolist(),median_stage_wall_us=np.median(span_us,axis=0).tolist())
    data=dict(stage_order=['validation','packing','compute'],origin='immediately before Pool::run',qpc_hz=hz,warmups=6,first_measured_seed=7606,topology=topology,rounds=samples,summary=summary,bitwise=True,hashes={k:hashlib.sha256(f.read_bytes()).hexdigest() for k,f in {**headers,**{k+'_dll':v for k,v in binaries.items()},'script':Path(__file__),'production_dll':ROOT/'fused_pe.dll'}.items()});args.output.write_text(json.dumps(data,separators=(',',':'))+'\n');print(summary)

if __name__=='__main__':main()
