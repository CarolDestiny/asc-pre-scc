"""Compare two Windows P/E DLLs on identical resident inputs and CPU sets.

check uses CPU2 only. scan times full sdpa calls with a preinitialized pool.
Use a pre-change CV DLL for --before and a freshly built CV DLL for --after.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import statistics
import tempfile
from time import perf_counter_ns
from unittest.mock import patch

import bench_pe as pe
import bench_sdpa as bench
from bench_pe_100x import bind_cv, generate, reference

SHAPES = {
    'decode': (1, 1, 1, 65536, 64, 64),
    'decode100': (1, 1, 1, 6553600, 64, 64),
    'heads': (8, 32, 4, 8, 64, 64),
    'heads100': (800, 32, 4, 8, 64, 64),
    'heads16': (8, 32, 16, 16, 64, 64),
}


def cpus(count):
    return [2] if count == 1 else sorted(([2, 3, 0, 1] + list(range(4, 20)))[:count])


def load_pool(stack, folder, path, count, tag):
    import _ctypes
    import candidate
    affinity = pe.Affinity()
    expected = cpus(count)
    mask = sum(1 << cpu for cpu in expected)
    dll = Path(folder) / f'{tag}_{count}.dll'
    shutil.copyfile(path, dll)
    lib = C.CDLL(str(dll))
    bind_cv(lib)
    stack.callback(_ctypes.FreeLibrary, lib._handle)
    stack.callback(lib.pe_shutdown)
    previous = affinity.thread(-2, mask)
    if not previous:
        raise C.WinError(C.get_last_error())
    try:
        topology = (C.c_int * 80)()
        n = lib.pe_topology(topology, len(topology))
        rows = [list(topology[i:i+4]) for i in range(0, 4*n, 4)]
        if [r[0] for r in rows] != expected:
            raise RuntimeError(f'{tag}, expected CPUs {expected}, got {rows}')
    finally:
        if not affinity.thread(-2, previous):
            raise C.WinError(C.get_last_error())
    if tag == 'after' and candidate._single_query_checked(lib) is None:
        raise RuntimeError('candidate DLL lacks the checked single-query export')
    return lib, rows


def check(lib):
    import numpy as np
    import candidate
    import baseline
    import test_pe
    import unittest
    with patch.object(candidate, '_pe_library', lambda: lib):
        tests = unittest.defaultTestLoader.loadTestsFromTestCase(test_pe.PETest)
        result = unittest.TextTestRunner().run(tests)
        if not result.wasSuccessful():
            raise AssertionError('existing P/E tests failed')
        rng = np.random.default_rng(6180)
        routes = Counter()
        errors = []
        invalid = finite_fallback = 0
        for b,h,lq,lk in [(1,1,1,n) for n in (1,3,63,64,65,256,257,4099,65536)] + [(8,32,4,8),(1,3,4,8),(8,32,16,16)]:
            arrays = [rng.uniform(-10,10,(b,h,n,64)).astype('f') for n in (lq,lk,lk)]
            sparse = np.zeros(lk, dtype='?')
            sparse[::17] = True
            for mask,causal,scale in ((None,False,.125),(None,False,-10.),(sparse[::-1],False,0.),
                                      (np.array(False),False,.125),(sparse,True,-1.)):
                kwargs = dict(attn_mask=mask,is_causal=causal,scale=scale)
                with pe.observe(candidate,routes):
                    actual = candidate.sdpa(*arrays,**kwargs)
                expected = baseline.sdpa(*arrays,**kwargs)
                np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=2e-6)
                errors.append(float(np.max(np.abs(actual.astype('d')-expected))))
            for a in arrays:
                saved = a.flat[-1]
                for bad in (np.inf,-np.inf,np.nan):
                    a.flat[-1] = bad
                    for causal in (True,False):
                        with np.testing.assert_raises(ValueError):
                            candidate.sdpa(*arrays,attn_mask=np.array(False),is_causal=causal)
                        invalid += 1
                a.flat[-1] = 12.
                with pe.observe(candidate,routes):
                    actual = candidate.sdpa(*arrays)
                expected = baseline.sdpa(*arrays)
                np.testing.assert_allclose(actual,expected,rtol=1e-4,atol=2e-6)
                finite_fallback += 1
                a.flat[-1] = saved
        assert routes['_pe_dispatch:True'] == len(errors)
        assert routes['_pe_dispatch:False'] == finite_fallback
        # Concurrent callers share the DLL, and mix direct and pool work on
        # independent buffers on either side of the 256-head dispatch cutoff.
        from concurrent.futures import ThreadPoolExecutor
        def parallel_compare(heads):
            data, _ = generate(np,heads,(1,heads,4,8,64,64))
            out = candidate.sdpa(*data)
            expected = reference(np,data,None,'heads')
            bench.check_output(np,out,expected,[])
            return float(np.max(np.abs(out-expected)))
        with ThreadPoolExecutor(4) as executor:
            concurrent_errors = list(executor.map(parallel_compare,(1,32,255,256,257,258,512,8)))
    return dict(existing_tests=result.testsRun, native_comparisons=len(errors),
                concurrent_calls=len(concurrent_errors),concurrent_max_abs_vs_fp64=max(concurrent_errors),
                max_abs_vs_baseline_f32=max(errors), rejected_nonfinite=invalid,
                verified_finite_fallbacks=finite_fallback, routes=dict(routes))


def scan(libs, cases, count_list, rounds, seed):
    import numpy as np
    import candidate
    rng = random.Random(seed)
    records = {}
    for name in cases:
        case_seed = seed + list(SHAPES).index(name)
        arrays, mask = generate(np,case_seed,SHAPES[name])
        before_hash = pe.fingerprints(arrays,mask)
        ref = reference(np,arrays,mask,'heads' if name.startswith('heads') else 'decode')
        trials, errors = [], {}
        modes = [(tag,n) for n in count_list for tag in libs[n]]
        for tag,n in modes:
            with patch.object(candidate,'_pe_library',lambda: libs[n][tag]):
                counts = Counter()
                with pe.observe(candidate,counts):
                    out = candidate.sdpa(*arrays)
                assert counts['_pe_dispatch:True'] == 1
                bench.check_output(np,out,ref,[])
                errors[f'{tag}_{n}'] = float(np.max(np.abs(out-ref)))
                candidate.sdpa(*arrays)
        # The two implementations run consecutively on identical core sets.
        # Reverse each pair on alternate rounds. Shuffle the core counts each round.
        first = {n:rng.randrange(2) for n in count_list}
        for ix in range(rounds):
            order = count_list.copy()
            rng.shuffle(order)
            for n in order:
                tags = ['before','after']
                if (first[n]+ix)%2:
                    tags.reverse()
                for tag in tags:
                    with patch.object(candidate,'_pe_library',lambda: libs[n][tag]):
                        start = perf_counter_ns()
                        out = candidate.sdpa(*arrays)
                        elapsed = perf_counter_ns()-start
                    trials.append(dict(round=ix,cores=n,variant=tag,ns=elapsed))
                    bench.check_output(np,out,ref,[])
        assert before_hash == pe.fingerprints(arrays,mask)
        median = {f'{tag}_{n}':statistics.median(t['ns'] for t in trials if t['variant']==tag and t['cores']==n)/1e6
                  for tag,n in modes}
        records[name] = dict(shape=SHAPES[name],seed=case_seed,input_sha256=before_hash,ns_trials=trials,
                             max_abs_vs_fp64=errors,median_ms=median)
        print(name,median,flush=True)
        del arrays,out,ref
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('check','scan'))
    parser.add_argument('--before',type=Path)
    parser.add_argument('--after',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--cases',nargs='+',choices=SHAPES,default=list(SHAPES))
    parser.add_argument('--cores',nargs='+',type=int,default=[1,2,4,8,12,16,20])
    parser.add_argument('--rounds',type=int,default=14)
    parser.add_argument('--seed',type=int,default=51870)
    args = parser.parse_args()
    if args.output.exists() or any(n<1 or n>20 for n in args.cores) or len(set(args.cores)) != len(args.cores):
        parser.error('use a new output file and distinct core counts from 1 to 20')
    if args.action=='scan' and (not args.before or args.rounds<2 or args.rounds%2):
        parser.error('scan needs --before and an even number of rounds >= 2')
    for key in bench.THREAD_VARS:
        os.environ[key]='1'
    os.environ.update(SDPA_KERNEL='qk12_pe',PE_LAYOUT='interleaved')
    counts = [1] if args.action=='check' else args.cores
    cpu_mask = sum(1<<i for i in set().union(*(cpus(n) for n in counts)))
    affinity = pe.Affinity()
    if affinity.masks()[0] & cpu_mask != cpu_mask or not affinity.process(-1,cpu_mask):
        raise RuntimeError('requested CPU set is unavailable')
    import numpy as np
    import candidate
    paths = {'after':args.after}
    if args.action=='scan':
        paths = {'before':args.before, **paths}
    report = dict(action=args.action,seed=args.seed,rounds=args.rounds if args.action=='scan' else 0,
                  sha256={tag:hashlib.sha256(path.read_bytes()).hexdigest() for tag,path in paths.items()},
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  candidate_sha256=hashlib.sha256(Path(candidate.__file__).read_bytes()).hexdigest(),
                  numpy=np.__version__,blas_threads=pe.blas_limit(np),workers={})
    with tempfile.TemporaryDirectory(prefix='bench_keys_heads_') as tmp, ExitStack() as stack:
        libs = {}
        for count in counts:
            libs[count] = {}
            for tag,path in paths.items():
                lib,topology = load_pool(stack,tmp,path,count,tag)
                libs[count][tag] = lib
                report['workers'][f'{tag}_{count}'] = topology
        if args.action=='check':
            report['correctness'] = check(libs[1]['after'])
        else:
            report['cases'] = scan(libs,args.cases,counts,args.rounds,args.seed)
    args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    if args.action=='check':
        print(report['correctness'])


if __name__=='__main__':
    main()
