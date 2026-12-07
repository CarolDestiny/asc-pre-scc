"""Measure per-core effective query-pair tile rates on the same hot 20480-square CV workload."""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import tempfile
from time import perf_counter_ns

from probe_pe_broadcast import ROOT, SOURCES, patch
from build_pe_tiles import cv_header

HOOK = '''
static thread_local int probe_weight=40;
struct alignas(64) QueryStat { long long tiles,start,end; };
static QueryStat stats[20]; static long long submitted,returned;
static long long tick(){LARGE_INTEGER x; QueryPerformanceCounter(&x);return x.QuadPart;}
extern "C" __declspec(dllexport) void set_weight(int w){probe_weight=w;}
extern "C" __declspec(dllexport) long long get_stats(long long* out){
    *out++=submitted;*out++=returned;
    for(auto& s:stats){*out++=s.tiles;*out++=s.start;*out++=s.end;}
    LARGE_INTEGER hz;QueryPerformanceFrequency(&hz);return hz.QuadPart;
}
'''


def build(folder):
    for f in SOURCES:
        if f!='pe_pool.hpp':shutil.copyfile(ROOT/f,folder/f)
    (folder/'pe_pool.hpp').write_text(cv_header());p=folder/'pe.cpp';p.write_text(patch(p.read_text(),'#include "pe_queries.inc"',HOOK+'\n#include "pe_queries.inc"'))
    p=folder/'pe_queries.inc';s=p.read_text();a=s.index('    const int e_percent =');b=s.index(';',a);s=s[:a]+'    const int e_percent = probe_weight'+s[b:];s=patch(s,'    pool.run([&](int w){\n        const bool nearest=', '    submitted=tick();\n    pool.run([&](int w){\n        stats[w].start=tick();\n        const bool nearest=');s=patch(s,'    });\n    return 1;','''        stats[w].end=tick();
    });
    returned=tick();
    for(int w=0;w<(int)compute.size();++w){auto sl=compute[w];long long tiles=0;
        for(int i=sl.begin;i<sl.end;i+=sl.step)tiles+=prefix[i+1]-prefix[i];stats[w].tiles=tiles;}
    return 1;''');p.write_text(s);dll=folder/'weights.dll';subprocess.run(['g++','-std=c++20','-O3','-mavx2','-mfma','-mstackrealign','-shared','-static','-pthread','-Wno-ignored-attributes',str(folder/'pe.cpp'),'-o',str(dll)],check=True);return dll


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',required=True,type=Path);ap.add_argument('--validation',nargs=2,type=Path,metavar=('BEFORE','AFTER'));ap.add_argument('--winner',type=int);args=ap.parse_args()
    if args.output.exists():ap.error('new output required')
    if args.validation and not args.winner:ap.error('validation requires --winner')
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',SDPA_KERNEL='qk12_pe',PE_LAYOUT='interleaved',PE_QUERY_PANEL='off',PE_MASK_PARALLEL='0')
    import numpy as np
    import candidate
    from bench_pe import Affinity
    from bench_pe_100x import SHAPES,bind_cv,generate,reference
    from bench_sdpa import check_output
    assert Affinity().process(-1,(1<<20)-1)
    artifact=build(Path(tempfile.mkdtemp(prefix='hot_weights_'))); inst=C.CDLL(str(artifact));bind_cv(inst);inst.set_weight.argtypes=[C.c_int];inst.get_stats.argtypes=[C.POINTER(C.c_longlong)];inst.get_stats.restype=C.c_longlong;buf=(C.c_longlong*62)()
    libs=[C.CDLL(str(p.resolve())) for p in args.validation] if args.validation else []
    for lib in [inst,*libs]:
        bind_cv(lib);topo=(C.c_int*80)();assert lib.pe_topology(topo,len(topo))==20 and list(topo)[::4]==list(range(20))
    original=candidate._pe_library;records=[];timings=[];rng=random.Random(291)
    weights=[40,args.winner] if args.validation else [24,28,30,32,34,36,40]
    nseeds=3 if args.validation else 2
    try:
        for ix in range(nseeds):
            seed=(20874 if args.validation else 19874)+ix
            arrays,mask=generate(np,seed,SHAPES['periodic']);ref=reference(np,arrays,mask,'periodic'); kw=dict(attn_mask=mask,is_causal=True)
            golden=None
            for trace in ([False,True] if args.validation else [True]):
                nround=12 if args.validation and not trace else 8 if args.validation else 14
                permutations=[]
                for group in range((nround+len(weights)-1)//len(weights)):
                    base=weights.copy();rng.shuffle(base)
                    for i in range(len(base)):permutations.append(base[i:]+base[:i])
                for round_no in range(-4,nround):
                    for w in (weights if round_no<0 else permutations[round_no]):
                        inst.set_weight(w);lib=inst if trace else libs[weights.index(w)];candidate._pe_library=lambda:lib
                        t=perf_counter_ns();out=candidate.sdpa(*arrays,**kw);ns=perf_counter_ns()-t
                        if round_no==-4:check_output(np,out,ref,[0])
                        h=hashlib.sha256(out).hexdigest()
                        if golden is None:golden=h
                        assert h==golden
                        if round_no>=0:
                            row=dict(seed=seed,round=round_no,weight=w,ns=ns)
                            if trace:
                                hz=inst.get_stats(buf);row.update(submit=buf[0],returned=buf[1],workers=np.array(buf[2:]).reshape(20,3).tolist());records.append(row)
                            else:timings.append(row)
    finally:
        candidate._pe_library=original
        for lib in [inst,*libs]:lib.pe_shutdown()
    def summarize(w):
        r=[x for x in records if x['weight']==w];arr=np.array([x['workers'] for x in r]);tiles,start,end=arr.transpose(2,0,1);assert (tiles.sum(1)==4374188).all();rates=tiles*hz/(end-start);rel=rates/np.median(rates[:,:8],axis=1)[:,None];gap=(end[:,8:].max(axis=1)-end[:,:8].max(axis=1))*1000/hz
        return dict(weight=w,full_ms=float(np.median([x['ns']/1e6 for x in r])),compute_ms=float(np.median([(x['returned']-x['submit'])*1000/hz for x in r])),signed_E_minus_P_ms=float(np.median(gap)),abs_gap_ms=float(np.median(abs(gap))),last_E=int((gap>0).sum()),per_worker_relative_to_median_P=np.percentile(rel,[25,50,75],axis=0).tolist(),per_worker_tiles_per_ms=np.median(rates/1000,axis=0).tolist())
    summaries=[summarize(w) for w in weights];print([(s['weight'],s['full_ms'],s['compute_ms'],s['signed_E_minus_P_ms']) for s in summaries]);report=dict(topology=list(topo),hz=hz,fields=['tiles','QPC work enter','QPC work leave'],weight_percent=weights,summary=summaries,records=records,uninstrumented=timings,independent_FP64_per_configuration_seed=True,all_outputs_per_seed_bitwise_equal=True,binaries_sha256={str(p.name):hashlib.sha256(p.read_bytes()).hexdigest() for p in [artifact,*(args.validation or [])]});args.output.write_text(json.dumps(report,separators=(',',':'))+'\n')

if __name__=='__main__':main()
