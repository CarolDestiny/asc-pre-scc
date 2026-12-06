"""Same CV scheduling, fixed 2048-square periodic causal head. Attribute wall time;
compare keeping only allocation capacity and repeating the same compute in a callback.
All replacements are compiled in a temporary directory. Never time simultaneous clients.
"""
import argparse
import ctypes as C
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import shutil
import subprocess
import tempfile
from time import perf_counter_ns

from probe_pe_slots import INSTRUMENT, ROOT
from probe_pe_broadcast import SOURCES, patch


def build(folder):
    for name in SOURCES:
        source = ROOT / ('controls/pe_pool_cv.hpp' if name == 'pe_pool.hpp' else name)
        shutil.copyfile(source, folder / name)
    header=folder/'pe_pool.hpp'
    header.write_text(patch(header.read_text(), 'int w = count * (e ? 2 : 5);', 'int w = count * (e ? (std::getenv("PROBE_E32") ? 8 : 10) : 25);'))
    p = folder / 'pe.cpp'
    text = patch(p.read_text(), 'pool.run([&](int w){', 'timed_workers(0,pool,[&](int w){')
    p.write_text(patch(text, '#include "pe_queries.inc"', INSTRUMENT + '''
static thread_local int copies=1, reuse=0;
static long long plan_ticks[2];
static int64_t counts[20];
extern "C" __declspec(dllexport) void settings(int n,int cache){copies=n;reuse=cache;}
extern "C" __declspec(dllexport) void plan_stats(long long* out){
    out[0]=plan_ticks[0];out[1]=plan_ticks[1];std::copy_n(counts,20,out+2);
}
#include "pe_queries.inc"'''))
    p = folder / 'pe_queries.inc'; s = p.read_text()
    s = patch(s,'    Class classes[8];','''    const auto before=now(); Class classes[8];
    static thread_local Class storage[8];
    const int repetitions=copies;''')
    s = patch(s,'    const bool indexed=', '    auto after_match=now();\n    const bool indexed=')
    s = patch(s,'            cl.keys.reset','''            if (reuse && storage[c].count==blocks && storage[c].keys) {
                cl.keys.swap(storage[c].keys); cl.values.swap(storage[c].values);
            } else {
            cl.keys.reset''')
    s = patch(s,'            cl.pack_slices=', '            }\n            cl.pack_slices=')
    s = patch(s,'    pool.run([&](int w){\n        for (int c=', '''    plan_ticks[0]=after_match-before;plan_ticks[1]=now()-after_match;
    timed_workers(1,pool,[&](int w){
        for (int c=''')
    s = patch(s,'    pool.run([&](int w){\n        const bool nearest=', '    timed_workers(2,pool,[&](int w){\n        const bool nearest=')
    s = patch(s,'        if (indexed && batch>0) {', '        for(int pass=0;pass<repetitions;++pass)\n        if (indexed && batch>0) {')
    s = patch(s,'    });\n    return 1;', '''    });
    for(int w=0;w<pool.size();++w){counts[w]=0;auto s=compute[w];
       for(int t=s.begin;t<s.end;t+=s.step) counts[w]+=prefix[t+1]-prefix[t];}
    if(reuse) for(int c=0;c<period;++c){storage[c].count=(classes[c].count+15)/16;
       storage[c].keys.swap(classes[c].keys);storage[c].values.swap(classes[c].values);}
    return 1;'''); p.write_text(s)
    dll=folder/'eff.dll'
    subprocess.run(['g++','-std=c++20','-O3','-mavx2','-mfma','-mstackrealign','-shared','-pthread','-static','-Wno-ignored-attributes',str(folder/'pe.cpp'),'-o',str(dll)],check=True)
    return dll


def child(pipe,dll,cpus,lighter):
    try:
        if lighter: os.environ['PROBE_E32']='1'
        else: os.environ.pop('PROBE_E32',None)
        import numpy as np
        import candidate as c, bench_sdpa as b
        from bench_pe import Affinity
        assert Affinity().process(-1,sum(1<<i for i in cpus))
        prod=c._pe_library(); lib=C.CDLL(str(dll))
        for fn in ('pe_validate','pe_queries','pe_shutdown','pe_topology'):getattr(lib,fn).argtypes=getattr(prod,fn).argtypes
        c._pe_library=lambda:lib
        n=len(cpus); topo=(C.c_int*(4*n))();assert lib.pe_topology(topo,len(topo))==n and list(topo)[::4]==cpus
        lib.settings.argtypes=[C.c_int,C.c_int];ptr=C.POINTER(C.c_longlong);lib.plan_stats.argtypes=[ptr];lib.pe_times.argtypes=[ptr];lib.pe_times.restype=C.c_longlong
        buf=(C.c_longlong*126)(); stats=(C.c_longlong*22)();pipe.send(('ok',list(topo)))
        from bench_sdpa import generate_mask
        mask=generate_mask(np,2048,2048,'boolean',42)
        while (request:=pipe.recv()) is not None:
            seed,copies,reuse=request; arrays=b.generate_inputs(np,seed,(1,1,2048,2048,64,64));lib.settings(copies,reuse)
            start=perf_counter_ns();out=c.sdpa(*arrays,attn_mask=mask,is_causal=True);ns=perf_counter_ns()-start
            hz=lib.pe_times(buf);lib.plan_stats(stats); stages=[]
            for a in np.array(buf).reshape(3,42):
                w=a[2:].reshape(20,2)[:n];assert np.all(a[0]<=w[:,0]) and np.all(w[:,0]<=w[:,1]) and np.all(w[:,1]<=a[1]);stages.append([int(a[0]),int(a[1]),*w.ravel().tolist()])
            pipe.send(('ok',dict(ns=ns,hz=hz,stages=stages,plan=list(stats)[:2],tiles=list(stats)[2:2+n],output=out)))
        lib.pe_shutdown()
    except BaseException:
        import traceback
        pipe.send(('error',traceback.format_exc()))
    finally:pipe.close()


def recv(conn):
    if not conn.poll(90):raise TimeoutError('probe timed out')
    tag,value=conn.recv()
    if tag!='ok':raise RuntimeError(value)
    return value


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if args.output.exists():parser.error('new output required')
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',SDPA_KERNEL='qk12_pe',PE_LAYOUT='interleaved')
    import numpy as np,bench_sdpa as b
    cpus={'1P':[2],'8P':list(range(8)),'20':list(range(20)),'20E32':list(range(20))}
    tmp=Path(tempfile.mkdtemp(prefix='periodic_eff_'));dll=build(tmp)
    conns={};procs=[];topo={};rows=[];rng=random.Random(45)
    try:
        for k,ids in cpus.items():
            conn,remote=mp.Pipe();p=mp.Process(target=child,args=(remote,dll,ids,k=='20E32'));p.start();remote.close();procs.append(p);conns[k]=conn;topo[k]=recv(conn)
        modes=[(k,1,0) for k in cpus]+[(k,6,0) for k in cpus]+[('20',1,1)]
        mask=b.generate_mask(np,2048,2048,'boolean',42); shape=(1,1,2048,2048,64,64); allowed=b.allowed_positions(np,shape,mask,True)
        order=[]
        for block in range(7):
            perm=list(modes);rng.shuffle(perm)
            for i in range(len(perm)):order.append(perm[i:]+perm[:i])
        for i,seq in enumerate(order):
            seed=8300+i;ref=b.performance_reference(np,*b.generate_inputs(np,seed,shape),mask,allowed);row={};bits=None
            for k,copies,reuse in seq:
                conns[k].send((seed,copies,reuse));v=recv(conns[k]);out=v.pop('output');b.check_output(np,out,ref,[0]);h=hashlib.sha256(out).hexdigest();assert bits is None or h==bits;bits=h;row[f'{k}_{copies}_{reuse}']=v
            if i>=len(modes):rows.append(dict(seed=seed,order=seq,measurements=row))
    finally:
        for c in conns.values():
            try:c.send(None)
            except OSError:pass
            c.close()
        for p in procs:
            p.join(5)
            if p.is_alive():p.terminate();p.join()
    report=dict(E_weight={'20':0.4,'20E32':0.32},rounds=rows,topology=topo,units='stage and plan timestamps in QPC ticks; ns full sdpa',stage_order=['validate','pack','compute'],bitwise_all_modes_and_FP64_checked=True,sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'controls/pe_pool_cv.hpp',ROOT/'candidate.py',ROOT/'pe.cpp',ROOT/'pe_queries.inc',ROOT/'fused.cpp',Path(__file__).resolve()]})
    args.output.write_text(json.dumps(report,separators=(',',':'))+'\n',encoding='utf8')

if __name__=='__main__':main()
