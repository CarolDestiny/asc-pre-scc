"""Change only coefficient broadcast reuse in the four-vector Horner body."""
import argparse
import ctypes
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import time

from probe_common import ROOT, NativeFixture, compile_dll


def weight_loop(reuse):
    # Four concurrent Horner chains, identical FMA issue order in both cases.
    # Separate broadcasts use the same architectural register (renamable).
    lines = []
    for step in range(12):
        for chain in range(4):
            if chain == 0 or not reuse:
                lines.append(f'vbroadcastsd {8*step}(%[table]), %%ymm0')
            lines.append(f'vfmadd132pd %[r{chain}], %%ymm0, %[p{chain}]')
    asm = '\\n\\t'.join(lines)
    table = ', '.join(f'1.0/{math.factorial(k)}' for k in range(11,-1,-1))
    outputs = ', '.join(f'[p{i}] "+&x"(poly[{i}])' for i in range(4))
    inputs = ', '.join(f'[r{i}] "x"(rem[{i}])' for i in range(4))
    return f'''    static constexpr double table[] = {{{table}}};
    Vec rem[4], multiplier[4], poly[4];
    for (int g=0; g<4; ++g) {{
        Vec x = logits[g]-splat(next);
        Vec valid = _mm256_cmp_pd(x,splat(-708),_CMP_GE_OQ);
        x = _mm256_max_pd(x,splat(-708));
        Vec n = _mm256_round_pd(x*splat(1.4426950408889634),_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        Vec r = _mm256_fnmadd_pd(n,splat(0.6931471803691238),x);
        rem[g] = _mm256_fnmadd_pd(n,splat(1.9082149292705877e-10),r);
        auto exponent = _mm256_cvtepi32_epi64(_mm256_cvtpd_epi32(n+splat(1023)));
        multiplier[g] = _mm256_and_pd(valid,_mm256_castsi256_pd(_mm256_slli_epi64(exponent,52)));
        poly[g] = splat(1./479001600);
    }}
    asm volatile("{asm}" : {outputs} : [table] "r"(table), {inputs} : "ymm0", "memory");
    for (int g=0; g<4; ++g) {{
        Vec w = poly[g]*multiplier[g];
        _mm256_store_pd(weights+4*g,w);
        sums += w;
    }}
'''


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    if args.output.exists(): ap.error('choose an unused output path')
    os.environ['OPENBLAS_NUM_THREADS']='1'
    api=ctypes.windll.kernel32
    api.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
    if not api.SetProcessAffinityMask(-1,4): raise ctypes.WinError()
    import _ctypes
    import re
    import numpy as np
    import candidate
    source=(ROOT/'fused.cpp').read_text('utf8')
    pos=source.index('    Vec sums =',source.index('static void consume16('))
    lo=source.index('    for (int g=0;',pos); hi=source.index('    row.sum =',lo)
    kernels={'production':candidate._native_head()}; libs=[]; bodies={}
    with tempfile.TemporaryDirectory(prefix='sdpa_coeff_') as tmp:
        try:
            for name, reuse in [('reload',False),('reuse',True)]:
                cpp=Path(tmp)/(name+'.cpp'); dll=cpp.with_suffix('.dll')
                cpp.write_text(source[:lo]+weight_loop(reuse)+source[hi:],encoding='utf8')
                compile_dll(cpp)
                asm=subprocess.check_output(['objdump','-d','-C','-M','intel','--no-show-raw-insn',str(dll)],text=True)
                # Extract the contiguous controlled sequence, excluding range reduction and V.
                seq=re.search(r'(?m)(?:^\s*[0-9a-f]+:\s+(?:vbroadcastsd ymm0,QWORD PTR \[[^\]]+\]|vfmadd132pd ymm\d+,ymm0,ymm\d+)\s*$\n){60,}',asm)
                assert seq, name
                text=seq[0]; counts=(text.count('vbroadcastsd'),text.count('vfmadd132pd'))
                assert counts==(12 if reuse else 48,48),counts
                bodies[name]=dict(broadcasts=counts[0],vector_fmas=counts[1])
                lib=ctypes.CDLL(str(dll)); libs.append(lib); fn=lib.fused_head
                fn.argtypes=kernels['production'].argtypes; fn.restype=None; kernels[name]=fn
            fixture = NativeFixture(4)
            call, out = fixture.call, fixture.out
            kernels['production'](*call);reference=out.copy();times={name:[] for name in kernels}
            orders=list(itertools.permutations(kernels))
            for turn in range(126):
                for name in orders[turn%6]:
                    before=time.perf_counter_ns();kernels[name](*call);elapsed=time.perf_counter_ns()-before
                    np.testing.assert_array_equal(out.view('u4'),reference.view('u4'))
                    if turn>=6:times[name].append(elapsed/1e6)
            paired=(1-np.array(times['reuse'])/np.array(times['reload']))*100
            result=dict(cpu=api.GetCurrentProcessorNumber(),shape=[1,1,2048,2048,64,64],seed=102,mask='boolean+causal',
                        production_sha256=hashlib.sha256((ROOT/'fused_avx2.dll').read_bytes()).hexdigest(),
                        verified_body=bodies,median_ms={k:statistics.median(t) for k,t in times.items()},
                        paired_saving_percentiles=np.percentile(paired,[25,50,75]).tolist(),
                        reuse_faster_pairs=int((paired>0).sum()),times_ms=times)
            args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8');print({k:v for k,v in result.items() if k!='times_ms'})
        finally:
            for lib in libs: _ctypes.FreeLibrary(lib._handle)


if __name__=='__main__': main()
