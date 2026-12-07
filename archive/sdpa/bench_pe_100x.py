"""100x attention pairs: single-call speedups and externally sampled steady-state CPU time on Windows."""
import argparse
import ctypes as C
import hashlib
import itertools
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import tempfile
import time

import bench_pe as pe
import bench_sdpa as bench
from bench_pe_tiles import configure_queries

ROOT=Path(__file__).resolve().parent
SHAPES={'periodic':(1,1,20480,20480,64,64),'decode':(1,1,1,6553600,64,64),'heads':(800,32,4,8,64,64)}


def generate(np,seed,shape):
    b,h,lq,lk,d,dv=shape; rng=np.random.default_rng(seed); arrays=[]
    for n,width in ((lq,d),(lk,d),(lk,dv)):
        a=np.empty((b,h,n,width),np.float32); flat=a.reshape(-1)
        for begin in range(0,flat.size,1<<19):
            block=flat[begin:begin+(1<<19)]; rng.random(out=block,dtype=np.float32);block*=20;block-=10
        arrays.append(a)
    mask=None
    if lq==20480:
        j=np.arange(lk); mask=np.empty((lq,lk),dtype=bool)
        for phase in range(3):mask[phase::3]=(j+phase)%3!=0
        mask[0]=False
    return arrays,mask


def reference(np,arrays,mask,kind):
    q,k,v=arrays;out=np.empty(q.shape,np.float64)
    if kind=='heads':
        for i in range(0,len(q),8):
            sl=slice(i,i+8);s=(q[sl].astype('d') @ k[sl].astype('d').swapaxes(-1,-2))*0.125
            s-=s.max(axis=-1,keepdims=True);np.exp(s,out=s);out[sl]=(s@v[sl])/s.sum(axis=-1,keepdims=True)
    elif kind=='periodic':
        q,k,v=(x[0,0].astype('d') for x in arrays);key_ids=np.arange(len(k))
        for i in range(0,len(q),64):
            end=min(i+64,len(q));s=(q[i:end]@k[:end].T)*0.125
            s[~(mask[i:end,:end] & (key_ids[:end]<=np.arange(i,end)[:,None]))]=-np.inf
            m=s.max(axis=1,keepdims=True);s-=np.where(np.isfinite(m),m,0.0);np.exp(s,out=s)
            den=s.sum(axis=1,keepdims=True);out[0,0,i:end]=s@v[:end]/np.where(den>0,den,1)
    else:
        # Independent FP64 reference, one full score row; K and V widened in chunks.
        k=k[0,0];v=v[0,0];q=q.ravel().astype('d');scores=np.empty(len(k),'d');weighted=np.zeros(64,'d')
        for i in range(0,len(k),16384):scores[i:i+16384]=(k[i:i+16384].astype('d')@q)*0.125
        scores-=scores.max();np.exp(scores,out=scores)
        for i in range(0,len(k),16384):weighted+=scores[i:i+16384]@v[i:i+16384].astype('d')
        out[0,0,0]=weighted/scores.sum()
    return out


def bind_cv(lib):
    configure_queries(lib);p,i,s=C.c_void_p,C.c_int,C.c_ssize_t
    lib.pe_keys_heads.argtypes=[p,p,p,p,s,s,s,s,i,i,i,i,C.c_double,i,p];lib.pe_shutdown.argtypes=[]
    lib.pe_topology.argtypes=[C.POINTER(i),i]


def worker(conn,name,seed,seconds):
    try:
        import numpy as np
        import candidate
        mask20=(1<<20)-1;aff=pe.Affinity();assert aff.masks()[0]&mask20==mask20 and aff.process(-1,mask20)
        if bench.available_memory()<13*2**30 and name=='decode':raise MemoryError('decode baseline requires 13 GiB of free physical RAM')
        serial=pe.frozen_module();src=ROOT/'fused_tiles.dll';cv20=candidate._tile_library();bind_cv(cv20)
        with tempfile.TemporaryDirectory(prefix='cv1_large_') as tmp:
            disk=Path(tmp)/'cv1.dll';shutil.copyfile(src,disk);cv1=C.CDLL(str(disk));bind_cv(cv1)
            with aff.pinned_caller():assert cv1.pe_topology(None,0)==1
            a=(C.c_int*80)();assert cv20.pe_topology(a,80)==20 and list(a)[::4]==list(range(20));topology=list(a)
            arrays,mask=generate(np,seed,SHAPES[name]);hashes=pe.fingerprints(arrays,mask);expected=reference(np,arrays,mask,name);empty=[0] if name=='periodic' else []
            kwargs=dict(attn_mask=mask,is_causal=name=='periodic');max_error=0.
            def verify(out):
                nonlocal max_error
                bench.check_output(np,out,expected,empty);max_error=max(max_error,float(np.max(np.abs(out-expected))))
            def prepare(mode):
                os.environ['SDPA_KERNEL']='qk12_repeat' if mode=='old' else 'qk12_pe'
                if mode=='old':return serial.sdpa
                candidate._pe_library=lambda:cv20 if mode=='cv20' else cv1
                return candidate.sdpa
            from contextlib import nullcontext
            from collections import Counter
            modes=['old','cv1','cv20'];routes={};trials=[]
            for mode in modes:
                fn=prepare(mode);counts=Counter()
                with (nullcontext() if mode=='cv20' else aff.pinned_caller()),pe.observe(serial if mode=='old' else candidate,counts):verify(fn(*arrays,**kwargs))
                if mode!='old':assert counts['_pe_dispatch:True']==1
                routes[mode]=dict(counts)
            for order in pe.orders(modes,6,seed):
                samples={}
                for mode in order:
                    fn=prepare(mode)
                    with nullcontext() if mode=='cv20' else aff.pinned_caller():
                        start=time.perf_counter_ns();out=fn(*arrays,**kwargs);samples[mode]=time.perf_counter_ns()-start
                    verify(out)
                trials.append(dict(order=order,ns=samples))
            fn=prepare('cv20');verify(fn(*arrays,**kwargs));conn.send(('ready',None));assert conn.recv()=='go'
            calls=[];start=time.perf_counter_ns();t=start
            while t-start<seconds*1e9:
                out=fn(*arrays,**kwargs);end=time.perf_counter_ns();calls.append(end-t);t=end
            conn.send(('window',(start,t)));verify(out);assert hashes==pe.fingerprints(arrays,mask)
            data=dict(name=name,shape=SHAPES[name],seed=seed,input_sha256=hashes,topology=topology,trials=trials,route=routes,max_abs_error=max_error,calls_ms=[t/1e6 for t in calls],window_s=(t-start)/1e9)
            cv1.pe_shutdown();import _ctypes;_ctypes.FreeLibrary(cv1._handle);conn.send(('done',data))
    except BaseException:
        import traceback
        conn.send(('error',traceback.format_exc()))
    finally:conn.close()


def run(name,seed,secs):
    import psutil
    conn,remote=mp.Pipe();p=mp.Process(target=worker,args=(remote,name,seed,secs));p.start();remote.close();proc=psutil.Process(p.pid)
    def recv(tag):
        t,value=conn.recv()
        if t!=tag:raise RuntimeError(str(value))
        return value
    def snapshot():
        t=time.perf_counter_ns();cpu=proc.cpu_times();cores=psutil.cpu_times(percpu=True)[:20];end=time.perf_counter_ns()
        return (t+end)//2,cpu.user+cpu.system,[(x.user+x.system,x.idle) for x in cores]
    try:
        recv('ready');raw=[snapshot()];conn.send('go')
        while not conn.poll(.2):raw.append(snapshot())
        begin,end=recv('window');data=recv('done'); samples=[]
        for (a,pa,ca),(b,pb,cb) in zip(raw,raw[1:]):
            if a<begin or b>end:continue
            dt=(b-a)/1e9;busy=[y[0]-x[0] for x,y in zip(ca,cb)];idle=[y[1]-x[1] for x,y in zip(ca,cb)]
            def rate(sl):return 100*sum(busy[sl])/(sum(busy[sl])+sum(idle[sl]))
            samples.append(dict(t=(b-begin)/1e9,dt=dt,process_pct=(pb-pa)/dt*5,system20_pct=rate(slice(None)),p_pct=rate(slice(0,8)),e_pct=rate(slice(8,20))))
        assert len(samples)>=secs*3;data['samples']=samples;return data
    finally:
        conn.close();p.join(10)
        if p.is_alive():p.terminate();p.join()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True,type=Path);ap.add_argument('--seconds',type=int,default=30);args=ap.parse_args()
    if args.output.exists() or args.seconds<5:ap.error('new output and at least 5 seconds required')
    for n in bench.THREAD_VARS:os.environ[n]='1'
    os.environ['PE_LAYOUT']='interleaved'
    data=dict(pool='20-core CV, CPU0-19, 8P+12E; new and old 1P on CPU2',seconds=args.seconds,interval_target_ms=200,method='Six balanced timing triples per shape; single fixed seeded resident input per case; independent full FP64 check. Separate continuous window only times production 20-core calls. Process % CPU time / wall / 20; per-core-group percentages all processes. Excludes partial boundary samples.',sha256={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ('fused_tiles.dll','fused_avx2.dll','candidate.py','bench_pe_100x.py')},cases=[])
    for idx,name in enumerate(SHAPES):
        print('starting',name,flush=True);c=run(name,9040+idx,args.seconds);data['cases'].append(c);print('finished',name,len(c['samples']),len(c['calls_ms']),flush=True)
        partial=args.output.with_suffix('.partial');partial.write_text(json.dumps(data,separators=(',',':'))+'\n',encoding='utf8')
    partial.rename(args.output)

if __name__=='__main__':main()
