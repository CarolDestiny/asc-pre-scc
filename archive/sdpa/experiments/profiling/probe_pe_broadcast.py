"""One periodic 2048^2 causal head: QPC dispatch timeline & serial-validation control.
Build in a temporary directory, never overwrite the production DLL. Single submitting caller.
"""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import tempfile
from time import perf_counter_ns

from _paths import PROFILING, ROOT
SOURCES = ('pe.cpp','fused.cpp','pe_pool.hpp','pe_queries.inc','pe_keys_heads.inc')
FLAGS = '-std=c++17 -O3 -mavx2 -mfma -mstackrealign -shared -pthread -static -Wno-ignored-attributes'.split()
HEADER = r'''
struct alignas(64) Marks { int64_t enter, exit, ack, tiles; };
struct Epoch { int64_t publish, notified, returned; Marks worker[64]; };
static Epoch epochs[3];
static int phase;
static int64_t tick() { LARGE_INTEGER x; QueryPerformanceCounter(&x); return x.QuadPart; }
'''
EXPORT = r'''
extern "C" __declspec(dllexport) long long pe_trace(long long* out, int n) {
    using namespace pe::detail;
    for (const Epoch& e: epochs) {
        *out++=e.publish; *out++=e.notified; *out++=e.returned;
        for (int i=0;i<n;++i) {
            auto w=e.worker[i]; *out++=w.enter; *out++=w.exit; *out++=w.ack; *out++=w.tiles;
        }
    }
    LARGE_INTEGER hz; QueryPerformanceFrequency(&hz);return hz.QuadPart;
}
'''

def patch(text, old, new):
    if text.count(old)!=1: raise RuntimeError(f'anchor mismatch: {old}')
    return text.replace(old,new)

def build(d):
    for f in SOURCES: shutil.copyfile(ROOT/('controls/pe_pool_cv.hpp' if f=='pe_pool.hpp' else f),d/f)
    pool=d/'pe_pool.hpp'; s=pool.read_text();s=patch(s,'using Invoke =',HEADER+'\nusing Invoke =')
    s=patch(s,'            try { invoke','            auto& stamp=epochs[phase].worker[index];\n            stamp.enter=tick();\n            try { invoke')
    s=patch(s,'            _mm_setcsr(previous);','            stamp.exit=tick();\n            _mm_setcsr(previous);')
    s=patch(s,'            if (--remaining','            stamp.ack=tick();\n            if (--remaining')
    s=patch(s,'        ++generation;','        ++generation;\n        auto& e=epochs[phase]; e.publish=tick();')
    s=patch(s,'        while (remaining)','        e.notified=tick();\n        while (remaining)')
    s=patch(s,'        context = nullptr;','        e.returned=tick();\n        context = nullptr;');pool.write_text(s+'\n'+EXPORT)
    q=d/'pe_queries.inc';s=q.read_text();s=patch(s,'    auto compute=pool.boundaries','    pe::detail::phase=1;\n    auto compute=pool.boundaries');s=patch(s,'    pool.run([&](int w){\n        const bool nearest','    pe::detail::phase=2;\n    pool.run([&](int w){\n        const bool nearest');s=patch(s,'        for (int t=s.begin;', '        int64_t tiles=0;\n        for (int t=s.begin;');s=patch(s,'            const Pair& p=pairs[t];','            tiles += prefix[t+1]-prefix[t];\n            const Pair& p=pairs[t];');s=patch(s,'    });\n    return 1;', '        pe::detail::epochs[2].worker[w].tiles=tiles;\n    });\n    return 1;');q.write_text(s)
    p=d/'pe.cpp';s=patch(p.read_text(),'        if (nq + 2*nk', '        pe::detail::phase=0;\n        if (nq + 2*nk');p.write_text(s)
    def compile(name): subprocess.run(['g++',*FLAGS,str(p),'-o',str(d/name)],check=True)
    compile('trace.dll')
    # Counterfactual: validation runs on the submitter; identical arithmetic
    # and checks, original (untraced) pools/packing/compute thereafter.
    for f in SOURCES: shutil.copyfile(ROOT/('controls/pe_pool_cv.hpp' if f=='pe_pool.hpp' else f),d/f)
    compile('cv.dll')
    p.write_text(patch(p.read_text(),'if (nq + 2*nk < 131072)','if (true)'));compile('serial.dll')

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if args.output.exists(): parser.error('new output required')
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',SDPA_KERNEL='qk12_pe',PE_LAYOUT='interleaved')
    import numpy as np
    import candidate as c, bench_sdpa as bench
    d=Path(tempfile.mkdtemp(prefix='pe_broadcast_'));build(d)
    orig=c._pe_library; production=orig(); n=production.pe_topology(None,0); assert 0<n<=20
    selected=(ct.c_int*(4*n))(); assert production.pe_topology(selected,len(selected))==n
    pin=ct.WinDLL('kernel32',use_last_error=True).SetProcessAffinityMask
    pin.argtypes=[ct.c_void_p,ct.c_size_t]
    if not pin(-1,sum(1<<cpu for cpu in list(selected)[::4])): raise ct.WinError(ct.get_last_error())
    libs={name:ct.CDLL(str(d/file)) for name,file in [('stock','cv.dll'),('trace','trace.dll'),('serial','serial.dll')]}
    stock=libs['stock']
    for lib in libs.values():
        for fn in ('pe_topology','pe_queries','pe_validate','pe_shutdown'): getattr(lib,fn).argtypes=getattr(production,fn).argtypes
    assert stock.pe_topology(None,0)==n
    topo=(ct.c_int*(4*n))(); assert stock.pe_topology(topo,len(topo))==n
    for lib in libs.values():
        a=(ct.c_int*(4*n))();assert lib.pe_topology(a,len(a))==n and list(a)==list(topo)
    trace=libs['trace'].pe_trace;trace.argtypes=[ct.POINTER(ct.c_longlong),ct.c_int];trace.restype=ct.c_longlong
    buf=(ct.c_longlong*(3*(3+4*n)))();hz=trace(buf,n)
    rows=[];rng=random.Random(310);mask=bench.generate_mask(np,2048,2048,'boolean',42)
    import itertools
    permutation=list(itertools.permutations(libs));orders=[]
    for _ in range(13):rng.shuffle(permutation);orders.extend(permutation)
    try:
        for i,order in enumerate(orders):
            arrays=bench.generate_inputs(np,3020+i,(1,1,2048,2048,64,64)); times={};outputs={}
            for k in order:
                c._pe_library=lambda:libs[k]; t=perf_counter_ns(); outputs[k]=c.sdpa(*arrays,attn_mask=mask,is_causal=True);times[k]=perf_counter_ns()-t
            assert all(np.array_equal(a.view('u4'),outputs['stock'].view('u4')) for a in outputs.values());assert trace(buf,n)==hz
            epochs=[]
            for p in range(3):
                b=p*(3+4*n);pub,notified,ret=buf[b:b+3];workers=np.array(buf[b+3:b+3+4*n]).reshape(n,4);assert (pub<=workers[:,0]).all() and (workers[:,0]<=workers[:,1]).all() and (workers[:,1]<=workers[:,2]).all() and (workers[:,2]<=ret).all()
                if p==2:assert min(workers[:,3])>0
                epochs.append(dict(pub=pub,notified=notified,ret=ret,workers=workers.tolist()))
            if i>=6:rows.append(dict(seed=3020+i,order=order,ns=times,epochs=epochs))
    finally:
        c._pe_library=orig
        for lib in libs.values(): lib.pe_shutdown()
    def pct(a):return np.percentile(a,[25,50,75],axis=0).tolist()
    summary={};tick=1e6/hz
    for p,label in enumerate(('validation','packing','compute')):
        samples=[];types=[];late=[];periods=[]
        for row in rows:
            e=row['epochs'][p]; w=np.array(e['workers']);start,end,ack,tiles=w.T;k=end.argmax();P=np.array(list(topo)[3::4])==0;latest=start.argmax();late.append(int(latest));types.append(int(k));periods.append([float(np.median((end-start)[P])*tick),float(np.median((end-start)[~P])*tick)])
            samples.append(np.array([e['ret']-e['pub'],e['notified']-e['pub'],start.min()-e['pub'],start.max()-e['pub'],start[k]-e['pub'],end[k]-start[k],e['ret']-end[k],e['ret']-ack.max(),end.max()-start.max()])*tick)
        summary[label]=dict(fields=['total','WakeAll_API','first_start','last_start','critical_worker_start','critical_worker_body','after_last_body','after_last_ack','last_body_minus_last_start'],us_p25_p50_p75=pct(samples),last_body_worker_counts=np.bincount(types,minlength=n).tolist(),last_start_worker_counts=np.bincount(late,minlength=n).tolist(),typical_P_E_body_us=pct(periods)[1])
    summary['compute_pub_minus_validation_pub_us']=pct([(r['epochs'][2]['pub']-r['epochs'][0]['pub'])*tick for r in rows]);summary['gap_validation_to_pack_us']=pct([(r['epochs'][1]['pub']-r['epochs'][0]['ret'])*tick for r in rows]);summary['full_ms']={k:pct([r['ns'][k]/1e6 for r in rows]) for k in libs};summary['serial_validation_speedup']=pct([r['ns']['stock']/r['ns']['serial'] for r in rows]);summary['serial_wins']=sum(r['ns']['serial']<r['ns']['stock'] for r in rows)
    inputs = (*SOURCES, 'controls/pe_pool_cv.hpp', 'candidate.py', 'fused_pe.dll',
              (PROFILING / 'probe_pe_broadcast.py').relative_to(ROOT).as_posix())
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in inputs}
    out = dict(topology=np.array(topo).reshape(n, 4).tolist(), qpc_hz=hz,
               worker_fields=['enter', 'exit', 'ack', 'estimated_compute_tiles'],
               summary=summary, rounds=rows, flags=FLAGS, bitwise_checked=True, hashes=hashes)
    args.output.write_text(json.dumps(out, separators=(',', ':')) + '\n', encoding='utf8')
    print(json.dumps(summary, indent=2))

if __name__=='__main__':main()
