"""Break down hot 20480-square query-split CPU duty using the original CV pool.
Stage callback lifetimes (QPC) and scheduled CPU time (GetThreadTimes) are distinct.
Use separate block totals to suppress Windows CPU-accounting tick quantization.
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
import time

from probe_pe_slots import ROOT, SOURCES, patch

HOOK=r'''
struct alignas(64) WTime { int64_t start,end,c0,c1,ms0,ms1,mc0,mc1; };
struct Phase { int64_t submit,ret; WTime w[20]; };
static Phase trace[3];
static int64_t hz;
static int64_t ticks(){LARGE_INTEGER t; QueryPerformanceCounter(&t); return t.QuadPart;}
static uint64_t word(FILETIME t){return (uint64_t(t.dwHighDateTime)<<32)|t.dwLowDateTime;}
static int64_t cpu(){FILETIME a,b,c,d; if(!GetThreadTimes(GetCurrentThread(),&a,&b,&c,&d))return -1;return word(c)+word(d);}
static inline void middle(int w){
    auto& m=trace[2].w[w];if(m.ms1) return;
    auto t=ticks();auto delta=t-trace[2].submit;
    if(!m.ms0 && delta>=hz/50){m.ms0=t;m.mc0=cpu();}
    else if(m.ms0 && delta>=hz*7/100){m.ms1=t;m.mc1=cpu();}
}
template<class F> static void timed(int stage,pe::Pool& pool,F&& f){
    LARGE_INTEGER freq;QueryPerformanceFrequency(&freq);hz=freq.QuadPart;
    auto& p=trace[stage];p.submit=ticks();
    pool.run([&](int w){auto& m=p.w[w];m.ms0=m.ms1=m.mc0=m.mc1=0;
        m.c0=cpu();m.start=ticks();f(w);m.end=ticks();m.c1=cpu();});p.ret=ticks();
}
extern "C" __declspec(dllexport) long long pe_hot_times(long long* out){
    for(auto& p:trace){*out++=p.submit;*out++=p.ret;for(auto& w:p.w){
        *out++=w.start;*out++=w.end;*out++=w.c0;*out++=w.c1;
        *out++=w.ms0;*out++=w.ms1;*out++=w.mc0;*out++=w.mc1;
    }}return hz;
}
'''

def build(d):
    for name in SOURCES:shutil.copyfile(ROOT/('controls/pe_pool_cv.hpp' if name=='pe_pool.hpp' else name),d/name)
    p=d/'pe.cpp';s=patch(p.read_text(),'pool.run([&](int w){','timed(0,pool,[&](int w){');p.write_text(patch(s,'#include "pe_queries.inc"',HOOK+'\n#include "pe_queries.inc"'))
    p=d/'pe_queries.inc';s=p.read_text();mark='pool.run([&](int w){';assert s.count(mark)==2
    s=s.replace(mark,'timed(1,pool,[&](int w){',1).replace(mark,'timed(2,pool,[&](int w){',1)
    p.write_text(patch(s,'            if (generic) {','            if (((t-s.begin)/s.step)%4==0) middle(w);\n            if (generic) {'))
    dll=d/'hot.dll';subprocess.run(['g++','-std=c++20','-O3','-mavx2','-mfma','-mstackrealign','-shared','-pthread','-static','-Wno-ignored-attributes',str(d/'pe.cpp'),'-o',str(dll)],check=True);return dll


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    if args.output.exists():ap.error('new output required')
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',SDPA_KERNEL='qk12_pe',PE_LAYOUT='interleaved')
    import numpy as np
    import candidate as c
    from bench_pe import Affinity
    from bench_pe_100x import bind_cv,generate,SHAPES,reference
    from bench_sdpa import check_output
    dll=build(Path(tempfile.mkdtemp(prefix='pe_hotcycle_'))); aff=Affinity();assert aff.process(-1,(1<<20)-1)
    stock=c._tile_library();inst=C.CDLL(str(dll));buf=(C.c_longlong*(3*162))();inst.pe_hot_times.argtypes=[C.POINTER(C.c_longlong)];inst.pe_hot_times.restype=C.c_longlong
    for lib in (stock,inst):
        bind_cv(lib);a=(C.c_int*80)();assert lib.pe_topology(a,len(a))==20 and list(a)[::4]==list(range(20))
    arrays,mask=generate(np,9040,SHAPES['periodic']);kw=dict(attn_mask=mask,is_causal=True);ref=reference(np,arrays,mask,'periodic'); phases=[];controls=[]
    for block in ('stock','trace','trace','stock'):
        c._pe_library=lambda:stock if block=='stock' else inst
        run=lambda:c.sdpa(*arrays,**kw);check_output(np,run(),ref,[0]);until=time.perf_counter()+5
        while time.perf_counter()<until:run()
        for _ in range(60):
            p0=time.process_time_ns();t0=time.perf_counter_ns();out=run();t1=time.perf_counter_ns();p1=time.process_time_ns()
            r=dict(wall_ns=t1-t0,process_ns=p1-p0,start_ns=t0,end_ns=t1)
            if block=='trace':
                hz=inst.pe_hot_times(buf);r['stages']=np.array(buf).reshape(3,162).tolist();phases.append(r)
            else:controls.append(r)
        check_output(np,out,ref,[0]);digest=hashlib.sha256(out).hexdigest()
        if block=='stock' and len(controls)==60:gold=digest
        assert digest==gold
    inst.pe_shutdown(); data=dict(shape=SHAPES['periodic'],seed=9040,topology=list(a),hz=hz,thread_cpu_unit='100 ns',worker_fields=['enter','leave','cpu_before','cpu_after','mid_enter','mid_leave','cpu_mid_before','cpu_mid_after'],middle_target_ms=[20,70],block_order=['stock','trace','trace','stock'],per_block_warm_seconds=5,control=controls,trace=phases,output_sha256=gold,hashes={x:hashlib.sha256((ROOT/x).read_bytes()).hexdigest() for x in ('probe_pe_hot_cycle.py','pe.cpp','pe_queries.inc','fused.cpp','controls/pe_pool_cv.hpp','fused_tiles.dll')});args.output.write_text(json.dumps(data,separators=(',',':'))+'\n')

if __name__=='__main__':main()
