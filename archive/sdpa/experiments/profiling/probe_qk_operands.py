"""P-core Q/K load scheduling and accumulator-dependency controls for direct16_8chain."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import statistics
import time

from probe_common import ROOT, NativeFixture, compile_dll

MAIN = ('stock', 'late', 'early_q', 'early_k', 'half_serial', 'half_split')
FULL_WIDTH = ('stock', 'full_serial', 'full_serial_early', 'full_split', 'full_split_early')


def loop(mode):
    # In the load-order tests process the same two d's, with identical 16 FMAs,
    # 4 broadcasts and 8 K loads. Only the odd-d loads move. The half-tile
    # controls both traverse two 2x8 tiles, leaving room for independent sums.
    if mode.startswith('full_'):
        # Compare eight versus twelve accumulators at the actual 2x16 width.
        # Split just two key groups (four chains); the remaining registers
        # hold broadcasts and one streamed K vector without spilling sums.
        split = mode.startswith('full_split')
        early = mode.endswith('_early')
        count = 12 if split else 8
        ins = []
        for odd in range(2):
            for h in range(2):
                if not (odd and early and h == 0):
                    ins.append(f'vbroadcastsd {h*512+odd*8}(%[q]), %%ymm{15 if odd and h==0 else 12+h}')
            if not odd and early:
                ins.append('vbroadcastsd 8(%[q]), %%ymm15')
            for t in range(4):
                ins.append(f'vmovupd {t*2048+32*odd}(%[k]), %%ymm14')
                for h in range(2):
                    i = 8+h*2+t if split and odd and t<2 else h*4+t
                    ins.append(f'vfmadd231pd %%ymm14, %%ymm{15 if odd and h==0 else 12+h}, %[a{i}]')
        body='\\n\\t'.join(ins)
        outputs=', '.join(f'[a{i}] "+&x"(acc[{i}])' for i in range(count))
        merge='if (t<2) dots[h][t] += acc[8+h*2+t];' if split else ''
        return f'''            Vec acc[{count}] = {{}};
            for (int d=0; d<64; d+=2) {{
                asm volatile("{body}" : {outputs}
                    : [q] "r"(q+r*64+d), [k] "r"(k+g*256+d*4) : "ymm12","ymm13","ymm14","ymm15","memory");
            }}
            for(int h=0;h<2;++h) for(int t=0;t<4;++t) {{ dots[h][t]=acc[h*4+t]; {merge} }}'''
    half = mode.startswith('half_')
    width = 2 if half else 4
    split = mode == 'half_split'
    count = 2 * width
    acc = count * (2 if split else 1)
    ins = []
    def load_q(odd):
        for h in range(2):
            ins.append(f'vbroadcastsd {512*h+8*odd}(%[q]), %%ymm{8+2*odd+h}')
    def load_k(odd, t, reg):
        ins.append(f'vmovupd {t*2048+32*odd}(%[k]), %%ymm{reg}')
    def fmas(odd, t, reg):
        for h in range(2):
            idx = (count if split and odd else 0)+h*width+t
            ins.append(f'vfmadd231pd %%ymm{reg}, %%ymm{8+2*odd+h}, %[a{idx}]')
    load_q(0)
    if mode == 'early_q': load_q(1)
    # Use the even K temporary only until both FMAs have consumed it. For
    # early_k the odd Q registers are still free during the even half.
    if mode == 'early_k':
        for t in range(width): load_k(1,t,12+t)
    for t in range(width):
        even_k = 10 if mode == 'early_k' else 12
        load_k(0,t,even_k); fmas(0,t,even_k)
    if mode != 'early_q': load_q(1)
    for t in range(width):
        if mode != 'early_k': load_k(1,t,12+t)
        fmas(1,t,12+t)
    body='\\n\\t'.join(ins)
    outputs=', '.join(f'[a{i}] "+&x"(acc[{i}])' for i in range(acc))
    regs=sorted({int(x) for line in ins for x in re.findall(r'%%ymm(\d+)',line)})
    clobbers=', '.join([*(f'"ymm{i}"' for i in regs),'"memory"'])
    merge=f'acc[{count}+i] + acc[i]' if split else 'acc[i]'
    return f'''            for (int tile=0; tile<4; tile+={width}) {{
                Vec acc[{acc}] = {{}};
                for (int d=0; d<64; d+=2) {{
                    asm volatile("{body}" : {outputs}
                        : [q] "r"(q+r*64+d), [k] "r"(k+(g+tile)*256+d*4) : {clobbers});
                }}
                for (int i=0; i<{count}; ++i) dots[i/{width}][tile+i%{width}] = {merge};
            }}'''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build',type=Path,required=True)
    parser.add_argument('--profile',action='store_true')
    parser.add_argument('--full-width',action='store_true')
    args=parser.parse_args(); folder=args.build.resolve()
    modes=FULL_WIDTH if args.full_width else MAIN
    os.environ['OPENBLAS_NUM_THREADS']='1'
    api=ctypes.windll.kernel32; api.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
    if not api.SetProcessAffinityMask(-1,4): raise ctypes.WinError()
    import numpy as np
    import candidate
    if not args.profile:
        src=(ROOT/'fused.cpp').read_text('utf8'); target='            for (int d=0; d<64; ++d) for (int t=0; t<4; ++t) accumulate(d,t);'
        assert src.count(target)==1
        for n in modes:
            dll=folder/(n+'.dll')
            if n=='stock': shutil.copy2(ROOT/'fused_avx2.dll',dll); continue
            cpp=dll.with_suffix('.cpp'); cpp.write_text(src.replace(target,loop(n)),encoding='utf8')
            compile_dll(cpp)
        for n in ('prefix','suffix'): shutil.copy2(folder/'stock.dll',folder/(n+'.dll'))
    kernels={}
    for n in (*modes,'prefix','suffix'):
        fn=ctypes.CDLL(str(folder/(n+'.dll'))).fused_head;fn.argtypes=candidate._native_head().argtypes;fn.restype=None;kernels[n]=fn
    fixture = NativeFixture(7)
    call, out = fixture.call, fixture.out
    kernels['stock'](*call);ref=out.copy();times={n:[] for n in modes};errors={}
    if args.profile:
        (folder/'ready').touch();deadline=time.monotonic()+150
        while not (folder/'go').exists():
            if time.monotonic()>deadline:raise TimeoutError('collector not ready')
            time.sleep(.1)
        for _ in range(280):kernels['prefix'](*call)
        for i in range(180):
            for n in modes[i%len(modes):]+modes[:i%len(modes)]:kernels[n](*call)
        for _ in range(50):kernels['suffix'](*call)
        return
    rng=random.Random(42)
    for block in range(1 + 60 // len(modes)):
        order=list(modes);rng.shuffle(order)
        for i in range(len(modes)):
            for n in order[i:]+order[:i]:
                start=time.perf_counter_ns();kernels[n](*call);ms=(time.perf_counter_ns()-start)/1e6
                if block: times[n].append(ms)
                if 'split' in n:np.testing.assert_allclose(out,ref,rtol=1e-5,atol=1e-6)
                else:np.testing.assert_array_equal(out.view('u4'),ref.view('u4'))
                if n not in errors:errors[n]=float(np.abs(out.astype('d')-ref).max())
    report=dict(cpu=2,seed=102,shape=[1,1,2048,2048,64,64],mask='boolean+causal',mode=7,times_ms=times,
                median_ms={n:statistics.median(t) for n,t in times.items()},max_abs_error=errors,
                sha256={n:hashlib.sha256((folder/(n+'.dll')).read_bytes()).hexdigest() for n in modes})
    (folder/'timing.json').write_text(json.dumps(report,indent=2),encoding='utf8');print(report['median_ms'],errors)


if __name__=='__main__':main()
