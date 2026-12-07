"""Compare P/E allocation and interleaving on the same long periodic causal head.

Separate persistent processes fix pool topology and PE_LAYOUT at initialization;
only one process computes at a time. This is diagnostic, not the 10x gate.
"""
import argparse
import ctypes
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from _paths import ROOT


def child(pipe, cpus, layout):
    try:
        for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
            os.environ[name]='1'
        os.environ['PE_LAYOUT']=layout
        os.environ['SDPA_KERNEL']='qk12_pe'
        pin=ctypes.WinDLL('kernel32',use_last_error=True).SetProcessAffinityMask
        pin.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
        if not pin(-1,sum(1<<n for n in cpus)): raise ctypes.WinError(ctypes.get_last_error())
        import numpy as np
        import candidate,bench_sdpa as bench
        lib=candidate._pe_library()
        size=lib.pe_topology(None,0)
        if size!=len(cpus): raise RuntimeError(f'{size} workers for CPUs {cpus}')
        shape=(1,1,2048,2048,64,64)
        mask=bench.generate_mask(np,2048,2048,'boolean',42)
        pipe.send(('ready', None))
        while True:
            seed=pipe.recv()
            if seed is None: break
            arrays=bench.generate_inputs(np,seed,shape)
            t=perf_counter_ns(); out=candidate.sdpa(*arrays,attn_mask=mask,is_causal=True); elapsed=perf_counter_ns()-t
            pipe.send(('ok',(elapsed,hashlib.sha256(out.tobytes()).hexdigest())))
    except BaseException:
        import traceback
        pipe.send(('error',traceback.format_exc()))
    finally:
        pipe.close()


def recv(pipe):
    if not pipe.poll(60): raise TimeoutError('worker timeout')
    tag,msg=pipe.recv()
    if tag=='error': raise RuntimeError(msg)
    return msg


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True); args=p.parse_args()
    if args.output.exists(): p.error('new output path required')
    # Discover groups using a helper child so no permanent pool competes with the run.
    import subprocess,sys
    code='import sys,ctypes,json;sys.path.insert(0,sys.argv[1]);import candidate as c; f=c._pe_library().pe_topology;n=f(None,0);a=(ctypes.c_int*(4*n))();assert f(a,4*n)==n;print(json.dumps(list(a)))'
    data=json.loads(subprocess.check_output([sys.executable,'-B','-c',code,str(ROOT)],text=True))
    topo=[data[i:i+4] for i in range(0,len(data),4)]
    ps=[r[0] for r in topo if not r[3]]; es=[r[0] for r in topo if r[3]]
    cluster=[r[0] for r in topo if r[1]==next(x[1] for x in topo if x[3])]
    configs=[('P1',ps[:1],'interleaved'),('E4',cluster,'interleaved'),('P-only',ps,'interleaved'),('all-interleaved',ps+es,'interleaved'),('all-contiguous',ps+es,'contiguous')]
    processes=[];connections={};timings={n:[] for n,_,_ in configs};trials=[]
    try:
        for n,cpus,layout in configs:
            parent,remote=mp.Pipe(); proc=mp.Process(target=child,args=(remote,cpus,layout));proc.start();remote.close();processes.append(proc);connections[n]=parent;recv(parent)
        names=list(connections)
        for i in range(18):
            seq=names[i%len(names):]+names[:i%len(names)]
            if i%2: seq=seq[::-1]
            hashes=set(); times={}
            for n in seq:
                c=connections[n];c.send(5100+i);dt,h=recv(c);times[n]=dt;hashes.add(h)
            if len(hashes)!=1: raise AssertionError('layout changed output bits')
            if i>=3:
                for n,t in times.items():timings[n].append(t)
                trials.append(dict(seed=5100+i,order=seq,ns=times))
        inputs = ('candidate.py', 'fused_pe.dll', Path(__file__).resolve().relative_to(ROOT).as_posix())
        hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in inputs}
        report = dict(shape=[1, 1, 2048, 2048, 64, 64], mask='periodic boolean + causal',
                      topology=topo, configs=configs, verified_bitwise=True, warmups=3, trials=trials,
                      median_ms={name: median(values) / 1e6 for name, values in timings.items()},
                      sha256=hashes)
        with args.output.open('x',encoding='utf8') as f:json.dump(report,f,indent=2);f.write('\n')
        print(report['median_ms'])
    finally:
        for conn in connections.values():
            try:conn.send(None)
            except OSError:pass
            conn.close()
        for proc in processes:
            proc.join(5)
            if proc.is_alive():proc.terminate();proc.join()


if __name__=='__main__':main()
