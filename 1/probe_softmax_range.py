"""Isolate round, remainder and power-of-two construction inside qk12_mask32.

The historical bias_round and shared_bias controls assume round-to-nearest-even
and intentionally leave the multiply and bias addition free to contract. The
shift_exp control uses the installed DLL. --profile uses a go-file for attaching
a sampling collector.
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import statistics
import time

from probe_common import ROOT, SHAPE, NativeFixture, compile_dll

MODES = ('stock', 'bias_round', 'shift_exp', 'one_fma', 'shared_bias')
START = '            Vec n = _mm256_round_pd('
END = '        }\n    }\n    Vec p[8]'


def range_body(source, mode):
    begin = source.index(START, source.index('static void consume_pair16'))
    end = source.index(END, begin)
    old = source[begin:end]
    # 1.5*2^52 has unit spacing throughout our [-1022, 0] range. Its
    # low bits encode the rounded integer in two's complement. A 52-bit
    # shift discards the high bits, leaving the exponent field and sign.
    # Keep the historical conversion-based control after promoting shift_exp.
    remainder = '            rem[j] = _mm256_fnmadd_pd('
    rebuild = old.index('\n', old.index(remainder)) + 1
    new = old[:rebuild] + '''            auto e = _mm256_cvtepi32_epi64(_mm256_cvtpd_epi32(n+splat(1023)));
            multiplier[j] = _mm256_and_pd(valid, _mm256_castsi256_pd(_mm256_slli_epi64(e,52)));
'''
    if mode in ('bias_round', 'shared_bias'):
        line = old.splitlines(keepends=True)[0]
        new = new.replace(line, '''            const Vec bias = splat(6755399441055744.0);
            Vec scaled = x*splat(1.4426950408889634);
            Vec rounded_bits = scaled + bias;
            Vec n = rounded_bits - bias;
''')
    if mode == 'one_fma':
        lo, hi = new.index('            Vec r ='), new.index('            auto e =')
        new = new[:lo] + '            rem[j] = _mm256_fnmadd_pd(n,splat(0.6931471805599453),x);\n' + new[hi:]
    if mode in ('shift_exp', 'shared_bias'):
        lo = new.index('            auto e =')
        bits = 'rounded_bits' if mode == 'shared_bias' else '(n + splat(6755399441055744.0))'
        new = new[:lo] + f'''            auto field = _mm256_slli_epi64(_mm256_castpd_si256({bits}),52);
            auto power = _mm256_add_epi64(field,_mm256_set1_epi64x(0x3ff0000000000000LL));
            multiplier[j] = _mm256_and_pd(valid,_mm256_castsi256_pd(power));
'''
    return source[:begin] + new + source[end:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', required=True, type=Path)
    parser.add_argument('--profile', action='store_true')
    args = parser.parse_args(); folder=args.build.resolve()
    os.environ['OPENBLAS_NUM_THREADS']='1'
    api=ctypes.windll.kernel32; api.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
    if not api.SetProcessAffinityMask(-1,4): raise ctypes.WinError()
    import numpy as np
    import candidate
    import bench_sdpa as bench
    if not args.profile:
        source=(ROOT/'fused.cpp').read_text('utf8')
        for n in MODES:
            dll=folder/(n+'.dll')
            if n=='shift_exp': shutil.copy2(ROOT/'fused_avx2.dll',dll); continue
            cpp=dll.with_suffix('.cpp');cpp.write_text(range_body(source,n),encoding='utf8')
            compile_dll(cpp)
        for n in ('prefix','suffix'):shutil.copy2(folder/'stock.dll',folder/(n+'.dll'))
    kernels={}
    for n in (*MODES,'prefix','suffix'):
        fn=ctypes.CDLL(str(folder/(n+'.dll'))).fused_head;fn.argtypes=candidate._native_head().argtypes;fn.restype=None;kernels[n]=fn
    fixture = NativeFixture(10)
    call, out = fixture.call, fixture.out
    allowed = bench.allowed_positions(np, SHAPE, fixture.mask, True)
    kernels['stock'](*call);ref=out.copy();errors={}
    for n in MODES:
        kernels[n](*call);errors[n]=float(np.max(np.abs(out.astype('d')-ref)))
        if n=='one_fma':np.testing.assert_allclose(out,ref,atol=1e-6,rtol=1e-6)
        else:np.testing.assert_array_equal(out.view('u4'),ref.view('u4'))
    if args.profile:
        (folder/'ready').touch();deadline=time.monotonic()+150
        while not (folder/'go').exists():
            if time.monotonic()>deadline:raise TimeoutError('collector not ready')
            time.sleep(.1)
        for _ in range(320):kernels['prefix'](*call)
        for i in range(400):
            offset=i%len(MODES)
            for n in MODES[offset:]+MODES[:offset]:kernels[n](*call)
        for _ in range(50):kernels['suffix'](*call)
        print('profile complete',flush=True);return
    times={n:[] for n in MODES};rng=random.Random(102)
    for block in range(17):
        order=list(MODES);rng.shuffle(order)
        for turn in range(len(order)):
            for n in order[turn:]+order[:turn]:
                start=time.perf_counter_ns();kernels[n](*call);elapsed=time.perf_counter_ns()-start
                if block:times[n].append(elapsed/1e6)
    # The two-row kernel falls back to consume16 if either row is all masked.
    both=allowed.reshape(1024,2,128,16).any(axis=3).all(axis=1)
    report=dict(cpu=2,shape=SHAPE,seed=102,mask='boolean+causal',mode=10,profile_calls=400,
                range_rows_per_call=int(both.sum())*2,max_abs_vs_stock=errors,times_ms=times,
                median_ms={n:statistics.median(t) for n,t in times.items()},
                sha256={n:hashlib.sha256((folder/(n+'.dll')).read_bytes()).hexdigest() for n in MODES})
    (folder/'timing.json').write_text(json.dumps(report,indent=2),encoding='utf8');print(report['median_ms'],errors,flush=True)


if __name__=='__main__':main()
