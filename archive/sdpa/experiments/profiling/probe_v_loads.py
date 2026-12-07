"""Paired P-core diagnostic: move four V loads earlier in the same inner loop."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import statistics
import tempfile
import time

from probe_common import ROOT, NativeFixture, compile_dll


def v_loop(early):
    def loads(key):
        return [f'vmovups {key*256+c*16}(%[v]), %%xmm{key*4+c}' for c in range(4)]

    def use(key):
        lines = [f'vbroadcastsd {key*8}(%[w]), %%ymm8']
        for c in range(4):
            reg = key*4+c
            lines += [f'vcvtps2pd %%xmm{reg}, %%ymm{reg}',
                      f'vfmadd231pd %%ymm{reg}, %%ymm8, %[a{c}]']
        return lines

    # No prefetch, conversion hoisting, extra FMA or different accumulator order.
    lines = loads(0) + (loads(1)+use(0) if early else use(0)+loads(1)) + use(1)
    asm = '\\n\\t'.join(lines)
    outputs = ', '.join(f'[a{c}] "+&x"(a[{c}])' for c in range(4))
    clobbers = ', '.join(f'"xmm{j}"' for j in range(9))
    return f'''        for (int key=0; key<16; key+=2) {{
            asm volatile("{asm}" : {outputs}
                : [v] "r"(v+64*key+d), [w] "r"(weights+key) : {clobbers}, "memory");
        }}
'''


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        ap.error('choose an unused output file')
    api = ctypes.windll.kernel32
    api.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    if not api.SetProcessAffinityMask(-1, 4):
        raise ctypes.WinError()
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    import numpy as np
    import candidate

    src = (ROOT/'fused.cpp').read_text('utf8')
    start = src.index('        for (int key=0; key<16; ++key) {', src.index('static inline void accumulate_values16'))
    end = src.index('        for (int c=0; c<4; ++c) _mm256_store_pd', start)
    timings = {name: [] for name in ('original', 'late', 'early')}
    # Windows holds loaded DLLs open. Explicitly unload before cleaning the private build directory.
    import _ctypes
    with tempfile.TemporaryDirectory(prefix='sdpa_v_loads_') as tmp:
        libs = []
        try:
            kernels = [candidate._native_head()]
            for name in ('late', 'early'):
                path = Path(tmp)/f'{name}.cpp'
                path.write_text(src[:start]+v_loop(name=='early')+src[end:], encoding='utf8')
                dll = path.with_suffix('.dll')
                compile_dll(path, warn_ignored_attributes=True)
                lib = ctypes.CDLL(str(dll)); libs.append(lib)
                fn = lib.fused_head
                fn.argtypes, fn.restype = kernels[0].argtypes, None
                kernels.append(fn)
            fixture = NativeFixture(4)
            args_native, out = fixture.call, fixture.out
            kernels[0](*args_native); reference = out.copy()
            import itertools
            orders = list(itertools.permutations(range(3)))
            for turn in range(66):
                for j in orders[turn % 6]:
                    start_ns = time.perf_counter_ns(); kernels[j](*args_native)
                    elapsed = (time.perf_counter_ns()-start_ns)/1e6
                    if turn >= 6: timings[list(timings)[j]].append(elapsed)
                    np.testing.assert_array_equal(out,reference)
            medians = {k:statistics.median(x) for k,x in timings.items()}
            paired = [100*(a-b)/a for a,b in zip(timings['late'],timings['early'])]
            result = dict(cpu=api.GetCurrentProcessorNumber(), mode='direct16_skip', workload='2048 causal + boolean',
                          source_sha256=hashlib.sha256((ROOT/'fused.cpp').read_bytes()).hexdigest(),
                          median_ms=medians, paired_early_saving_percent=np.percentile(paired,[25,50,75]).tolist(),
                          early_faster_pairs=sum(x>0 for x in paired), times_ms=timings)
            args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
            print(medians,result['paired_early_saving_percent'],result['early_faster_pairs'])
        finally:
            for lib in libs: _ctypes.FreeLibrary(lib._handle)


if __name__ == '__main__':
    main()
