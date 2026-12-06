"""Factorial AVX2 Horner scheduling probe: same 24 coefficient loads and FMAs per pair."""
import argparse
import ctypes
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import statistics
import tempfile
import time

from probe_common import ROOT, NativeFixture, compile_dll


def pair_source(interleave, early):
    # Both axes preserve the values, number of loads and FMA order within a chain.
    # Two register slots let us issue a coefficient load one operation ahead.
    schedule = list(itertools.product(range(12), range(2))) if interleave else [
        (step, chain) for chain in range(2) for step in range(12)]
    def load(i):
        step, _ = schedule[i]
        return f'vbroadcastsd {8*step}(%[coeff]), %%ymm{4+i%2}'

    instructions = [load(0)] if early else []
    for i, (_, chain) in enumerate(schedule):
        if not early:
            instructions.append(load(i))
        elif i+1 < len(schedule):
            instructions.append(load(i+1))
        # vfmadd132pd dest,r/add order in AT&T: dest = dest * r + coeff
        instructions.append(f'vfmadd132pd %[r{chain}], %%ymm{4+i%2}, %[p{chain}]')
    asm = '\\n\\t'.join(instructions)
    return '''static inline void exp_pair(Vec x0, Vec x1, Vec& w0, Vec& w1) {
    static constexpr double coeff[] = {1./39916800,1./3628800,1./362880,1./40320,
        1./5040,1./720,1./120,1./24,1./6,0.5,1,1};
    const Vec input[2] = {x0,x1};
    Vec remainder[2], multiplier[2];
    for (int j=0; j<2; ++j) {
        Vec x = _mm256_max_pd(input[j], splat(-708));
        Vec n = _mm256_round_pd(x*splat(1.4426950408889634), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        Vec r = _mm256_fnmadd_pd(n, splat(0.6931471803691238), x);
        remainder[j] = _mm256_fnmadd_pd(n, splat(1.9082149292705877e-10), r);
        auto exponent = _mm256_cvtepi32_epi64(_mm256_cvtpd_epi32(n+splat(1023)));
        multiplier[j] = _mm256_and_pd(_mm256_cmp_pd(input[j],splat(-708),_CMP_GE_OQ),
                                      _mm256_castsi256_pd(_mm256_slli_epi64(exponent,52)));
    }
    Vec p0=splat(1./479001600), p1=p0;
    asm volatile("ASM" : [p0] "+&x"(p0), [p1] "+&x"(p1)
                 : [coeff] "r"(coeff), [r0] "x"(remainder[0]), [r1] "x"(remainder[1])
                 : "ymm4", "ymm5", "memory");
    w0=p0*multiplier[0]; w1=p1*multiplier[1];
}
'''.replace('ASM',asm)


PAIR_LOOP = '''    for (int g=0; g<4; g+=2) {
        Vec a,b;
        exp_pair(logits[g]-splat(next), logits[g+1]-splat(next), a, b);
        _mm256_store_pd(weights+4*g,a);
        _mm256_store_pd(weights+4*g+4,b);
        sums += a; sums += b;
    }
'''


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists(): ap.error('choose a new output path')
    import _ctypes
    api = ctypes.windll.kernel32
    api.SetProcessAffinityMask.argtypes = [ctypes.c_void_p,ctypes.c_size_t]
    if not api.SetProcessAffinityMask(-1,4): raise ctypes.WinError()
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    import numpy as np
    import candidate
    source = (ROOT/'fused.cpp').read_text('utf8')
    pos = source.index('static void consume16(')
    start = source.index('    for (int g=0;',source.index('    Vec sums =',pos))
    end = source.index('    row.sum =',start)
    names = ['original','serial_late','serial_early','interleave_late','interleave_early']
    with tempfile.TemporaryDirectory(prefix='sdpa_poly_') as tmp:
        libraries = []
        try:
            kernels = [candidate._native_head()]
            for name in names[1:]:
                cpp = Path(tmp)/(name+'.cpp')
                cpp.write_text(source[:pos]+pair_source(name.startswith('interleave'),name.endswith('early'))+
                               source[pos:start]+PAIR_LOOP+source[end:], encoding='utf8')
                dll = cpp.with_suffix('.dll')
                compile_dll(cpp)
                lib=ctypes.CDLL(str(dll)); libraries.append(lib)
                fn=lib.fused_head; fn.argtypes=kernels[0].argtypes; fn.restype=None; kernels.append(fn)
            fixture = NativeFixture(4)
            call, out = fixture.call, fixture.out
            kernels[0](*call); reference=out.copy()
            timings={name:[] for name in names}; rng=random.Random(102)
            for block in range(13):
                order=list(range(len(names))); rng.shuffle(order)
                for turn in range(len(order)):
                    for j in order[turn:]+order[:turn]:
                        before=time.perf_counter_ns(); kernels[j](*call); elapsed=time.perf_counter_ns()-before
                        np.testing.assert_array_equal(out.view('u4'),reference.view('u4'))
                        if block: timings[names[j]].append(elapsed/1e6)
            summary={name:statistics.median(rows) for name,rows in timings.items()}
            report=dict(median_ms=summary,times_ms=timings,cpu=api.GetCurrentProcessorNumber(),
                        mode='direct16_skip',seed=102,shape=[1,1,2048,2048,64,64],mask='boolean+causal',
                        dll_sha256=hashlib.sha256((ROOT/'fused_avx2.dll').read_bytes()).hexdigest())
            args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8');print(summary)
        finally:
            for lib in libraries: _ctypes.FreeLibrary(lib._handle)


if __name__=='__main__':
    main()
