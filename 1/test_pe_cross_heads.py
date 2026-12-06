"""Verify the production 4x8 size thresholds, cross-batch lanes, tails and fallbacks on Windows."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import tempfile
from threading import Barrier
from unittest.mock import patch

import bench_pe as pe
import bench_sdpa as bench
from bench_pe_100x import generate
from bench_pe_keys_heads import load_pool


def reference(np, arrays, scale, mask=None, causal=False):
    q,k,v=(a.reshape(-1,a.shape[-2],64) for a in arrays)
    out=np.empty(q.shape,'d')
    for i in range(0,len(q),128):
        sl=slice(i,i+128)
        scores=(q[sl].astype('d')@k[sl].astype('d').swapaxes(-1,-2))*scale
        if mask is not None:
            scores=np.where(mask,scores,-np.inf)
        if causal:
            scores=np.where(np.arange(8)<=np.arange(4)[:,None],scores,-np.inf)
        maximum=scores.max(axis=-1,keepdims=True)
        scores-=np.where(np.isfinite(maximum),maximum,0.)
        np.exp(scores,out=scores)
        total=scores.sum(axis=-1,keepdims=True)
        out[sl]=(scores@v[sl])/np.where(total>0,total,1.)
    return out.reshape(arrays[0].shape)


def run(args):
    for name in bench.THREAD_VARS:
        os.environ[name]='1'
    os.environ.update(SDPA_KERNEL='qk12_pe',PE_LAYOUT='interleaved')
    import numpy as np
    import candidate
    affinity=pe.Affinity()
    mask20=(1<<20)-1
    assert affinity.masks()[0]&mask20==mask20 and affinity.process(-1,mask20)
    fenv=C.CDLL('ucrtbase')
    fenv.fegetround.argtypes=[]; fenv.fesetround.argtypes=[C.c_int]
    outcomes=[]; invalid=[]; rounded=[]; fallback=[]
    with tempfile.TemporaryDirectory(prefix='cross_final_validation_') as tmp, ExitStack() as stack:
        lib,topology=load_pool(stack,tmp,args.dll,20,'production')
        old,_=load_pool(stack,tmp,args.old_pool,20,'oldpool')
        stack.enter_context(patch.object(candidate,'_pe_library',lambda: lib))

        def verify(arrays,label,scale=.125,mask=None,causal=False):
            want=reference(np,arrays,scale,mask,causal)
            route=Counter()
            with pe.observe(candidate,route):
                got=candidate.sdpa(*arrays,attn_mask=mask,is_causal=causal,scale=scale)
            bench.check_output(np,got,want,[])
            assert route['_pe_dispatch:True']==1
            outcomes.append(dict(label=label,shape=arrays[0].shape[:2],scale=scale,
                                 max_abs=float(np.max(np.abs(got-want)))))

        for heads in (1023,1024,1025,25599,25600,25601,25602,25603):
            # 8534*3 means groups of four straddle real batch boundaries.
            b,h=(8534,3) if heads==25602 else (1,heads)
            arrays,_=generate(np,701000+heads,(b,h,4,8,64,64))
            before=pe.fingerprints(arrays,None)
            verify(arrays,'size',scale=-.125 if heads%2 else .125)
            if heads==25603:
                verify(arrays,'zero scale',scale=0.)
                mask=(np.arange(8)%3!=1)[::-1]
                verify(arrays,'negative stride Boolean mask',mask=mask)
                verify(arrays,'causal',causal=True)
                verify(arrays,'fully masked',mask=np.array(False))
                for array_index,a in enumerate(arrays):
                    view=a.reshape(heads,-1)
                    for head in (3,25599,25600,25601,25602):
                        saved=view[head,-1]
                        for bad in (np.nan,np.inf,-np.inf):
                            view[head,-1]=bad
                            with np.testing.assert_raises(ValueError):
                                candidate.sdpa(*arrays)
                            invalid.append([array_index,head,str(bad)])
                        view[head,-1]=saved
                    # Exercise the public finite-outlier fallback once for each input.
                    head=(3,25599,25602)[array_index]; saved=view[head,-1];view[head,-1]=12
                    want=reference(np,arrays,.125); route=Counter()
                    with pe.observe(candidate,route): got=candidate.sdpa(*arrays)
                    assert route['_pe_dispatch:False']==1
                    bench.check_output(np,got,want,[])
                    fallback.append(dict(input=array_index,head=head,max_abs=float(np.max(np.abs(got-want)))))
                    view[head,-1]=saved
            if heads in (1024,25603):
                # Compare bytewise with the unspecialized pool under the same
                # rounding mode, including the mode inherited by worker threads.
                def compute(target):
                    out=np.empty_like(arrays[0]);q,k,v=arrays
                    rc=target.pe_keys_heads(q.ctypes.data,k.ctypes.data,v.ctypes.data,None,0,0,0,0,
                                           b,h,4,8,.125,0,out.ctypes.data)
                    assert rc==1
                    return out
                previous=fenv.fegetround()
                try:
                    for mode in (0x100,0x200,0x300):
                        assert fenv.fesetround(mode)==0
                        expected=compute(old); actual=compute(lib)
                        assert fenv.fegetround()==mode
                        assert np.array_equal(expected.view('uint32'),actual.view('uint32'))
                        rounded.append(dict(heads=heads,mode=hex(mode),bitwise_equal=True))
                finally:
                    assert fenv.fesetround(previous)==0
            assert before==pe.fingerprints(arrays,None)
        # Simultaneous full cross-head calls and different-size dispatches use
        # independent output buffers and share a single DLL and worker team.
        gate=Barrier(4)
        def concurrent(heads):
            arrays,_=generate(np,705000+heads,(1,heads,4,8,64,64))
            want=reference(np,arrays,.125); gate.wait(timeout=60)
            got=candidate.sdpa(*arrays)
            bench.check_output(np,got,want,[])
            return dict(heads=heads,max_abs=float(np.max(np.abs(got-want))))
        with ThreadPoolExecutor(4) as pool:
            callers=list(pool.map(concurrent,(25601,25603,1024,1025)))
    return dict(dll_sha256=hashlib.sha256(args.dll.read_bytes()).hexdigest(),
                control_dll_sha256=hashlib.sha256(args.old_pool.read_bytes()).hexdigest(),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                candidate_sha256=hashlib.sha256(Path(candidate.__file__).read_bytes()).hexdigest(),
                numpy=np.__version__,workers=topology,full_fp64_comparisons=outcomes,
                rejected_nonfinite=invalid,finite_outlier_fallbacks=fallback,
                non_nearest_matches_unspecialized_pool=rounded,concurrent_callers=callers)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dll',type=Path,required=True)
    parser.add_argument('--old-pool',type=Path,required=True,help='Unspecialized full-pool DLL (before the direct 4x8 kernel).')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists(): parser.error('new output required')
    result=run(args)
    args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print({name:len(value) for name,value in result.items() if isinstance(value,list)})
