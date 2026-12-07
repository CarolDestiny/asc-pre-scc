"""Build and compare three weight polynomials in the complete direct16_skip kernel.

Use --build DIR for the fixed-core timing experiment. For VTune attach, reuse
that directory and specify --profile. Touch DIR/go after starting collection.
The distinct prefix/suffix DLLs verify coverage of the measured kernel calls.
"""
import argparse
import ctypes
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import time

from probe_common import ROOT, SHAPE, NativeFixture, compile_dll

NAMES = ('horner12', 'horner6', 'evenodd12')


def weight_helper(source, name):
    start = source.index('static inline Vec exp_weight')
    end = source.index('\n}', start) + 2
    helper = source[start:end].replace('exp_weight(', 'exp_weight_probe(')
    lo = helper.index('    Vec p =')
    hi = helper.index('    auto exponent', lo)
    def horner(var, degrees, arg):
        degrees = iter(degrees)
        lines = [f'    Vec {var} = splat(1.0/{math.factorial(next(degrees))});']
        for k in degrees:
            lines.append(f'    {var} = _mm256_fmadd_pd({var}, {arg}, splat(1.0/{math.factorial(k)}));')
        return '\n'.join(lines) + '\n'
    if name in ('equal11', 'equal11_scaled'):
        numerator = 1 if name == 'equal11' else 2**25
        poly = (f'    const Vec c = splat({numerator}.0/39916800);\n    Vec p = c;\n'
                '    for (int i=0; i<12; ++i) p = _mm256_fmadd_pd(p,r,c);\n')
    elif name == 'horner6':
        poly = horner('p', range(6,-1,-1), 'r')
    else:
        poly = ('    Vec z = r*r;\n' + horner('even', range(12,-1,-2), 'z')
                + horner('odd', range(11,0,-2), 'z') + '    Vec p = _mm256_fmadd_pd(odd,r,even);\n')
    return helper[:lo] + poly + helper[hi:]


def build(folder, names):
    source = (ROOT/'fused.cpp').read_text('utf8')
    for name in names:
        text = source
        if name != 'horner12':
            weight = 'Vec w = exp_weight(logits[g] - splat(next));'
            assert text.count(weight) == 1
            text = text.replace(weight, weight.replace('exp_weight(', 'exp_weight_probe('))
            text = text.replace('struct Row {', weight_helper(source,name)+'\n\nstruct Row {')
        cpp = folder/(name+'.cpp'); cpp.write_text(text,encoding='utf8')
        compile_dll(cpp)
    for name in ('prefix','suffix'):
        shutil.copyfile(folder/'horner12.dll',folder/(name+'.dll'))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--build', required=True, type=Path)
    ap.add_argument('--profile',action='store_true')
    ap.add_argument('--equal-coefficients', action='store_true', help='compare production weights with all coefficients equal to 1/11!')
    args = ap.parse_args(); folder=args.build.resolve()
    names = ('horner12', 'equal11', 'equal11_scaled') if args.equal_coefficients else NAMES
    if not args.profile: build(folder, names)
    api=ctypes.windll.kernel32; api.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
    if not api.SetProcessAffinityMask(-1,4): raise ctypes.WinError()
    os.environ['OPENBLAS_NUM_THREADS']='1'
    import numpy as np
    import bench_sdpa as bench
    import candidate
    fixture = NativeFixture(4)
    call, out = fixture.call, fixture.out
    allowed = bench.allowed_positions(np, SHAPE, fixture.mask, True)
    groups=int(allowed.reshape(2048,-1,16).any(axis=2).sum())
    def load(name):
        fn=ctypes.CDLL(str(folder/(name+'.dll'))).fused_head
        fn.argtypes=candidate._native_head().argtypes;fn.restype=None
        return fn
    kernels={name:load(name) for name in (*names,'prefix','suffix')}
    if args.profile:
        (folder/'ready').touch(); deadline=time.monotonic()+180
        while not (folder/'go').exists():
            if time.monotonic()>deadline: raise TimeoutError('waiting for collector')
            time.sleep(.1)
        for _ in range(380): kernels['prefix'](*call)
        for turn in range(300):
            for name in names[turn%len(names):]+names[:turn%len(names)]: kernels[name](*call)
        for _ in range(60): kernels['suffix'](*call)
        return
    kernels['horner12'](*call); baseline=out.copy()
    errors={}; timings={n:[] for n in names}; orders=list(itertools.permutations(names))
    for turn in range(66):
        for n in orders[turn%len(orders)]:
            start=time.perf_counter_ns();kernels[n](*call); elapsed=time.perf_counter_ns()-start
            if turn>=6:timings[n].append(elapsed/1e6)
            if turn==0:
                assert np.isfinite(out).all() and (out[0,0,0]==0).all()
                errors[n]={'max_abs_vs_A':float(np.max(np.abs(out.astype('d')-baseline))),
                           'different_float32_values':int(np.count_nonzero(out!=baseline))}
    report=dict(seed=102,cpu=api.GetCurrentProcessorNumber(),shape=[1,1,2048,2048,64,64],
                mask='boolean + causal',groups_per_call=groups,native_ms=timings,errors=errors,
                sha256={n:hashlib.sha256((folder/(n+'.dll')).read_bytes()).hexdigest() for n in names})
    (folder/'timing.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print('groups',groups,'median_ms',{n:statistics.median(t) for n,t in timings.items()},'errors',errors)


if __name__=='__main__': main()
