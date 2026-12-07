"""Full paired comparison: v00, diagnostic CV control, diagnostic CV with dense4q."""
import ctypes as C
import hashlib
import itertools
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median, geometric_mean
from time import perf_counter_ns

import suite

MODES = ('v00', 'cv_control', 'cv_dense4q')
SPECIAL = (
    ('square2048', (1,1,2048,2048,64,64), 'none', False, 0),
    ('rect512x2048', (1,1,512,2048,64,64), 'none', False, 0),
    ('square1024', (1,1,1024,1024,64,64), 'none', False, 0),
    ('periodic_causal', (1,1,2048,2048,64,64), 'boolean', True, 0),
    ('decode', (1,1,1,65536,64,64), 'none', False, 0),
    ('heads4x8', (8,32,4,8,64,64), 'none', False, 0),
    ('wide_d', (1,1,8192,8192,8192,16), 'none', False, 0),
)


def run(tmp, out):
    kernel = C.windll.kernel32
    if not kernel.SetProcessAffinityMask(C.c_void_p(-1), C.c_size_t((1<<20)-1)):
        raise C.WinError()
    sys.path.insert(0, str(suite.SRC))
    import bench_sdpa as b
    for key in b.THREAD_VARS:
        os.environ[key] = '20'
    for key in ('PE_LAYOUT', 'PE_QUERY_PANEL', 'PE_MASK_PARALLEL', 'PE_TILE_SHAPE'):
        os.environ.pop(key, None)
    os.environ['SDPA_KERNEL'] = 'qk12_pe_cv'
    import numpy as np
    import candidate as c
    import baseline
    hw = b.hardware_metadata()
    assert hw['cpu_affinity'] == list(range(20)) and b.openblas_thread_limit(np) == 20
    lib = C.CDLL(str(tmp/'diag.dll'))
    c._bind_pe(lib)
    top = (C.c_int*80)()
    assert lib.pe_topology(top, len(top)) == 20 and list(top)[::4] == list(range(20))
    fn = lib.diagnostic_head
    fn.restype = None
    fn.argtypes = c._native_head().argtypes
    lib.diagnostic_mode.argtypes = [C.c_int]
    lib.diagnostic_mode.restype = None
    c._native_head = lambda: fn
    c._tile_library = lambda: lib

    def select(mode):
        lib.diagnostic_mode(int(mode == 'cv_dense4q'))
        return baseline.sdpa if mode == 'v00' else c.sdpa

    def path(shape, kind, causal):
        bsz, heads, lq, lk, d, dv = shape
        if kind != 'none' or causal or d != 64 or dv != 64 or lq%8 or lk%32:
            return 'unchanged'
        return 'query_cv' if bsz*heads == 1 and lq*lk > 256**2 else 'serial'

    files = [suite.SRC/n for n in ('baseline.py','candidate.py','bench_sdpa.py','_numpy_sdpa.py','fused_avx2.dll','fused_tiles.dll')]
    files += [tmp/n for n in ('diag.dll','fused.cpp','pe.cpp','pe_queries.inc','pe_keys_heads.inc','pe_pool.hpp')]
    files += [Path(__file__), Path(suite.__file__)]
    data = dict(hardware=hw, blas_threads=20, topology=list(top), numpy=np.__version__, python=sys.version,
                flags=suite.FLAGS, modes=MODES, sha256={p.name:suite.exp.sha(p.read_bytes()) for p in files},
                checks={m:b.check_small_inputs(np,select(m)) for m in MODES}, cases=[], complete=False)
    partial = out.with_suffix('.partial.json')
    cases = (*b.CASES, *b.STRESS_CASES, *SPECIAL)
    try:
        for ix, case in enumerate(cases):
            name,shape,kind,causal,zero=case
            stride=2 if name=='stress_strided128' else 1
            free=b.available_memory()
            if free is None or free < b.memory_estimate(case,stride=stride)+(2<<30):
                raise MemoryError((name, free))
            orders=list(itertools.permutations(MODES)); random.Random(7462+ix).shuffle(orders)
            rows=[]; errors={m:0. for m in MODES}
            execution_path=path(shape,kind,causal)
            for i,order in enumerate([MODES,MODES[::-1],*orders]):
                seed=1822501+ix*233+i
                arrays=b.generate_inputs(np,seed,shape,zero,stride)
                mask=b.generate_mask(np,*shape[2:4],kind,seed)
                inputs=arrays if mask is None else (*arrays,mask)
                def digest():
                    return [hashlib.sha256(a if a.flags.c_contiguous else a.tobytes()).hexdigest() for a in inputs]
                initial=digest()
                allowed=b.allowed_positions(np,shape,mask,causal); empty=np.flatnonzero(~allowed.any(axis=1))
                ref=b.performance_reference(np,*arrays,mask,allowed); del allowed
                opts=dict(attn_mask=mask,is_causal=causal)
                times={}; control=None
                for m in order:
                    f=select(m)
                    start=perf_counter_ns(); res=f(*arrays,**opts); times[m]=perf_counter_ns()-start
                    b.check_output(np,res,ref,empty)
                    errors[m]=max(errors[m],float(np.max(np.abs(res-ref))))
                    if m!='v00' and execution_path=='unchanged':
                        if control is None: control=res
                        else: assert np.array_equal(control,res), name
                assert digest()==initial, name
                if i>=2: rows.append(dict(seed=seed,order=order,input_sha256=initial,ns=times))
                del arrays, inputs, mask, opts, ref, res, control
            ms={m:median(r['ns'][m] for r in rows)/1e6 for m in MODES}
            def pair(a,z):
                return dict(ratio=ms[a]/ms[z],paired=median(r['ns'][a]/r['ns'][z] for r in rows),wins=sum(r['ns'][a]>r['ns'][z] for r in rows))
            data['cases'].append(dict(name=name,shape=shape,mask=kind,causal=causal,stride=stride,path=execution_path,
                                      free_bytes=free,ms=ms,max_abs=errors,rows=rows,increment=pair(*MODES[1:]),
                                      over_v00=pair(MODES[0],MODES[2]),control_over_v00=pair(*MODES[:2])))
            partial.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
            print(f'{ix+1}/{len(cases)}',name,execution_path,ms,flush=True)
        groups={'all': data['cases'], 'core':data['cases'][:len(b.CASES)],
                'stress':data['cases'][len(b.CASES):len(b.CASES)+len(b.STRESS_CASES)],
                'special':data['cases'][-len(SPECIAL):],
                'hits':[x for x in data['cases'] if x['path']!='unchanged'],
                'unchanged':[x for x in data['cases'] if x['path']=='unchanged'],
                'query_cv':[x for x in data['cases'] if x['path']=='query_cv'],
                'serial':[x for x in data['cases'] if x['path']=='serial']}
        data['summary']={k:dict(n=len(v),**{m:dict(geomean=geometric_mean(x[m]['ratio'] for x in v),faster=sum(x[m]['ratio']>1 for x in v)) for m in ('increment','over_v00','control_over_v00')}) for k,v in groups.items()}
        assert data['sha256']=={p.name:suite.exp.sha(p.read_bytes()) for p in files}
        data['complete']=True
        partial.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
        partial.rename(out)
    finally:
        lib.pe_shutdown()


if __name__=='__main__':
    out=Path(sys.argv[1]).resolve()
    if out.exists() or out.with_suffix('.partial.json').exists(): raise FileExistsError(out)
    if len(sys.argv) == 4 and sys.argv[2] == '--worker':
        run(Path(sys.argv[3]).resolve(), out)
    elif len(sys.argv) == 2:
        # On Windows the loaded DLL is locked until the worker has exited.
        with tempfile.TemporaryDirectory() as work:
            suite.build(Path(work))
            subprocess.run([sys.executable, '-B', __file__, str(out), '--worker', work], check=True)
    else:
        raise SystemExit('usage: full_suite.py OUTPUT.json')
