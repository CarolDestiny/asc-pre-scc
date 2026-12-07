"""Full-call dense4q policy vs stock, P/E single cores and actual CV20. Windows.
Usage: python suite.py path-to-new-results.json [--build-only BUILD_DIR | --built BUILD_DIR]
"""
import argparse, ctypes as C, hashlib, json, os, platform, shutil, subprocess, sys, tempfile
from pathlib import Path
from statistics import median, geometric_mean
from time import perf_counter_ns
import bench as exp
HERE=Path(__file__).resolve().parent
SRC=exp.ROOT/'1'
FLAGS='-std=c++20 -O3 -mavx2 -mfma -mstackrealign -shared -pthread -static -Wno-ignored-attributes -Wl,--export-all-symbols'.split()

def build(tmp):
    exp.build(tmp)
    stock=(tmp/'fused.cpp').read_text(); assert stock==(SRC/'fused.cpp').read_text()
    unit=(tmp/'unit.cpp').read_text(); assert unit.startswith(stock)
    for name in ('pe.cpp','pe_keys_heads.inc','pe_queries.inc'):
        shutil.copyfile(SRC/name,tmp/name)
    sys.path.insert(0,str(SRC)); from build_pe_tiles import cv_header
    (tmp/'pe_pool.hpp').write_text(cv_header())
    (tmp/'fused.cpp').write_text(unit+'''\nstatic int enable4=0;
extern "C" __declspec(dllexport) void diagnostic_mode(int active){enable4=active;}
extern "C" __declspec(dllexport) void diagnostic_head(const double* q,const double* k,const float* v,const uint8_t* m,ptrdiff_t rs,ptrdiff_t ks,int nq,int nk,double scale,int causal,int mode,float* out){
 if(enable4 && !m && !causal && mode==12 && _MM_GET_ROUNDING_MODE()==_MM_ROUND_NEAREST) dense<3>(q,k,v,nq,nk,scale,out);
 else fused_head(q,k,v,m,rs,ks,nq,nk,scale,causal,mode,out);
}\n''')
    p=tmp/'pe_queries.inc'; s=p.read_text(); marker='    pool.run([&](int w){\n        const bool nearest='
    assert s.count(marker)==1
    p.write_text(s.replace(marker,'''    // Dense workers own complete eight-query tiles; pack/validation unchanged.
    if(enable4 && !mask && !causal && _MM_GET_ROUNDING_MODE()==_MM_ROUND_NEAREST){
        auto tiles=pool.boundaries(lq/8,nullptr);
        pool.run([&](int w){ auto s=tiles[w]; alignas(32) double query[8*64];
          for(int tile=s.begin;tile<s.end;tile+=s.step){
            int i=tile*8; for(int h=0;h<8;++h) widen(q+ptrdiff_t(i+h)*64,query+64*h);
            dense<3>(query,classes[0].keys.get(),v,8,keys,scale,out+ptrdiff_t(i)*64);
          }
        }); return 1;
    }
'''+marker))
    subprocess.run(['g++',*FLAGS,'pe.cpp','-o','diag.dll'],cwd=tmp,check=True)

def child(tmp,out,config):
    ids={'P':[2],'E':[8],'CV20':list(range(20))}[config]; cv=config=='CV20'
    kernel=C.windll.kernel32
    if not kernel.SetProcessAffinityMask(C.c_void_p(-1),sum(1<<i for i in ids)): raise C.WinError()
    sys.path.insert(0,str(SRC)); import bench_sdpa as b
    for k in b.THREAD_VARS: os.environ[k]='20' if cv else '1'
    for k in ('PE_LAYOUT','PE_QUERY_PANEL','PE_MASK_PARALLEL','PE_TILE_SHAPE'):os.environ.pop(k,None)
    os.environ['SDPA_KERNEL']='qk12_pe_cv' if cv else 'qk12_repeat'
    import numpy as np, candidate as c
    hw=b.hardware_metadata(); assert hw['cpu_affinity']==ids and b.openblas_thread_limit(np)==(20 if cv else 1)
    lib=C.CDLL(str(tmp/'diag.dll')); c._bind_pe(lib)
    top=(C.c_int*(4*len(ids)))(); assert lib.pe_topology(top,len(top))==len(ids) and list(top)[::4]==ids
    fn=lib.diagnostic_head; fn.restype=None; fn.argtypes=c._native_head().argtypes
    c._native_head=lambda:fn; c._tile_library=lambda:lib
    lib.diagnostic_mode.argtypes=[C.c_int];lib.diagnostic_mode.restype=None
    def select(m):lib.diagnostic_mode(int(m=='new'))
    cases=[*b.CASES,('square2048',(1,1,2048,2048,64,64),'none',False,0),('rect512x2048',(1,1,512,2048,64,64),'none',False,0),('square1024',(1,1,1024,1024,64,64),'none',False,0),('periodic_causal',(1,1,2048,2048,64,64),'boolean',True,0),('decode',(1,1,1,65536,64,64),'none',False,0),('heads4x8',(8,32,4,8,64,64),'none',False,0)]
    data=dict(config=config,hardware=hw,topology=list(top),blas_threads=b.openblas_thread_limit(np),numpy=np.__version__,python=platform.python_version(),compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],flags=FLAGS,sha256={p.name:exp.sha(p.read_bytes()) for p in (tmp/'diag.dll',tmp/'fused.cpp',tmp/'pe_queries.inc',tmp/'pe.cpp',tmp/'pe_pool.hpp',tmp/'pe_keys_heads.inc',SRC/'candidate.py',SRC/'bench_sdpa.py',HERE/'suite.py')},checks={},cases=[])
    for mode in ('old','new'):
        select(mode);data['checks'][mode]=b.check_small_inputs(np,c.sdpa)
    for ix,(name,shape,kind,causal,zero) in enumerate(cases):
        elig=kind=='none' and not causal and shape[4:]==(64,64) and shape[2]%8==0 and shape[3]%32==0
        path='unchanged' if not elig else ('query CV' if cv and shape[0]*shape[1]==1 and shape[2]*shape[3]>256**2 else 'serial')
        rows=[]; err=0.
        for r in range(10):
            seed=914773+ix*733+r; args=b.generate_inputs(np,seed,shape,zero); mask=b.generate_mask(np,*shape[2:4],kind,seed)
            arrays=args if mask is None else (*args,mask); dig=lambda:[hashlib.sha256(a).hexdigest() for a in arrays]; before=dig()
            allowed=b.allowed_positions(np,shape,mask,causal); empty=np.flatnonzero(~allowed.any(axis=1)); ref=b.performance_reference(np,*args,mask,allowed)
            order=['old','new'] if (ix+r)%2==0 else ['new','old']; times={}
            for m in order:
                select(m); start=perf_counter_ns(); res=c.sdpa(*args,attn_mask=mask,is_causal=causal); times[m]=perf_counter_ns()-start
                b.check_output(np,res,ref,empty); err=max(err,float(np.max(np.abs(res-ref))))
            assert before==dig()
            if r>=2: rows.append(dict(seed=seed,order=order,ns=times))
        old,new=(median(t['ns'][m] for t in rows)/1e6 for m in ['old','new']); ratio=old/new
        data['cases'].append(dict(name=name,shape=shape,path=path,ms=[old,new],speedup=ratio,paired=median(t['ns']['old']/t['ns']['new'] for t in rows),wins=sum(t['ns']['old']>t['ns']['new'] for t in rows),max_abs=err,rows=rows));print(config,name,path,round(ratio,3),flush=True)
    out.write_text(json.dumps(data,indent=2));lib.pe_shutdown()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path);p.add_argument('--built',type=Path);p.add_argument('--build-only',type=Path);p.add_argument('--config',choices=['P','E','CV20']);a=p.parse_args();out=a.out.resolve()
    if out.exists():raise FileExistsError(out)
    if a.build_only:
        a.build_only.mkdir();build(a.build_only.resolve());sys.exit()
    if a.config:child(a.built.resolve(),out,a.config);sys.exit()
    with tempfile.TemporaryDirectory() as d:
        tmp=a.built.resolve() if a.built else Path(d)
        if not a.built:build(tmp)
        results=[]
        for config in ('CV20','P','E'):
            part=out.with_name(out.stem+'-'+config+'.json');subprocess.run([sys.executable,__file__,str(part),'--built',str(tmp),'--config',config],check=True);results.append(json.loads(part.read_text()))
        with out.open('x') as f:json.dump({r['config']:{path:geometric_mean(c['speedup'] for c in r['cases'] if path=='all' or (c['path']!='unchanged')==(path=='affected')) for path in ('all','affected','unchanged')} for r in results},f,indent=2)
