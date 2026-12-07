"""Windows dense single-P full-call comparison against 63413a5. Pass a new JSON path."""
import ctypes as C
import hashlib
import itertools
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
REV = '63413a5'
FLAGS = '-std=c++17 -O3 -mavx2 -mfma -mstackrealign -shared -Wl,--export-all-symbols -static-libgcc -static-libstdc++'.split()
MODES = ['fused_head','dense2','dense4pair','dense4share']

def sha(data): return hashlib.sha256(data).hexdigest()

def build(tmp):
    for name in ('candidate.py','baseline.py','fused.cpp'):
        data = subprocess.check_output(['git','show',f'{REV}:1/{name}'],cwd=ROOT)
        (tmp/name).write_bytes(data)
    stock=(tmp/'fused.cpp').read_text()
    begin=stock.index('    for (int h=0; h<2; ++h) {\n        Vec scores[4]')
    end=stock.index('    if (share_values) accumulate_shared_values16',begin)
    body=stock[begin:end].replace('            else scores[g] = masked_score(dots[h][g], bits[h][group+g], scale);','            else static_assert(AllVisible);').replace('    alignas(32) double weights[2][16];','').replace('        if (!share_values) accumulate_values16(rows[h],weights[h],v,correction[h]);','')
    prefix='template<bool SharedRound, bool AllVisible> static void make_weights(Row* rows,const Vec (&dots)[2][4],double scale,double weights[][16],double* correction) {\n    Vec rem[8],multiplier[8]; double next[2];\n'
    dot=(HERE.parent/'panel4q8k'/'panel4q8k.inc').read_text().split('// Invoke exactly')[0]
    unit=stock+'\n'+dot+'\n'+prefix+body+'}\n'+(HERE/'dense.inc').read_text()
    (tmp/'unit.cpp').write_text(unit)
    subprocess.run(['g++',*FLAGS,'unit.cpp','-o','fused_avx2.dll'],cwd=tmp,check=True)

def run(tmp,out):
    if not C.windll.kernel32.SetProcessAffinityMask(C.c_void_p(-1),4): raise C.WinError()
    pm,sm=C.c_size_t(),C.c_size_t()
    assert C.windll.kernel32.GetProcessAffinityMask(C.c_void_p(-1),C.byref(pm),C.byref(sm)) and pm.value==4
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',SDPA_KERNEL='qk12_shared_round')
    sys.path.insert(0,str(tmp))
    import numpy as np
    import candidate,baseline
    lib=candidate._native_library(); stock=candidate._native_head(); funcs={}
    for name in MODES:
        fn=getattr(lib,name); fn.argtypes=stock.argtypes; fn.restype=None; funcs[name]=fn
    report=dict(revision=REV,cpu='i9-14900HX',affinity_mask=pm.value,python=platform.python_version(),numpy=np.__version__,compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],flags=FLAGS,sha256={p.name:sha(p.read_bytes()) for p in (tmp/'baseline.py',tmp/'candidate.py',tmp/'unit.cpp',tmp/'fused_avx2.dll',HERE/'dense.inc',Path(__file__))},methods=MODES,checks=[],cases=[])
    def trial(nq,nk,seed,order,scale=None,kind='normal'):
        rng=np.random.default_rng(seed)
        args=[rng.uniform(-1,1,(1,1,n,64)).astype('f') for n in (nq,nk,nk)]
        if kind=='extreme':
            args[0].fill(10); args[1][:,:,::2]=10; args[1][:,:,1::2]=-10
        for x in args: x.flags.writeable=False
        initial=[sha(x) for x in args]; ref=baseline.sdpa(*args,scale=scale); times={}; errors={}
        for name in order:
            candidate._native_head=lambda:funcs[name]
            start=perf_counter_ns(); res=candidate.sdpa(*args,scale=scale); times[name]=perf_counter_ns()-start
            np.testing.assert_allclose(res,ref,rtol=1e-3,atol=1e-4); assert res.dtype==np.float32 and res.shape==ref.shape
            errors[name]=float(np.max(np.abs(res-ref)))
        assert initial==[sha(x) for x in args]
        return dict(seed=seed,order=order,ns=times,max_abs=errors)
    for n,k,sc,kind in [(8,32,0,'normal'),(24,96,-10,'normal'),(16,64,10,'extreme')]:
        report['checks'].append(trial(n,k,11,MODES,sc,kind))
    for n in (256,1024,2048):
        orders=list(itertools.permutations(MODES)); random.Random(7600+n).shuffle(orders)
        for i in range(2): trial(n,n,500+n+i,MODES if not i else MODES[::-1])
        rows=[trial(n,n,9000+n+i,order) for i,order in enumerate(orders)]
        ms={m:median(r['ns'][m] for r in rows)/1e6 for m in MODES}
        pairs={a+'/'+b:dict(speedup=median(r['ns'][a]/r['ns'][b] for r in rows),wins=sum(r['ns'][a]>r['ns'][b] for r in rows)) for a,b in itertools.combinations(MODES,2)}
        report['cases'].append(dict(n=n,warmups=2,median_ms=ms,paired=pairs,trials=rows)); print(n,ms,pairs,flush=True)
    with out.open('x') as stream: json.dump(report,stream,indent=2)

if __name__=='__main__':
    out=Path(sys.argv[1]).resolve()
    if out.exists(): raise FileExistsError(out)
    if len(sys.argv)>2: run(Path(sys.argv[2]),out)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            build(Path(tmp)); subprocess.run([sys.executable,__file__,str(out),tmp],check=True)
