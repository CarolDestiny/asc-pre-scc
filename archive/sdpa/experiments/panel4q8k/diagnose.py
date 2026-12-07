"""Build into a new scratch directory. Run 'bench' under the shared PE20 benchmark lock."""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from time import perf_counter_ns
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from build_pe_tiles import cv_header
from bench_pe import Affinity, fingerprints
from bench_pe_100x import generate, reference
from bench_sdpa import check_output

MODES = ('2q16k', '4q8k')
FLAGS = '-std=c++20 -O3 -mavx2 -mfma -mstackrealign -shared -pthread -static -Wno-ignored-attributes'.split()


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'expected one occurrence of {old!r}')
    return text.replace(old, new)


def build(folder):
    folder.mkdir(parents=True, exist_ok=False)
    for name in ('fused.cpp', 'pe.cpp', 'pe_keys_heads.inc', 'pe_queries.inc'):
        shutil.copyfile(ROOT/name, folder/name)
    (folder/'pe_pool.hpp').write_text(cv_header())
    shutil.copyfile(HERE/'panel4q8k.inc', folder/'panel4q8k.inc')
    inc = folder/'pe_queries.inc'
    text = replace_once(inc.read_text(), 'template<bool Nearest>\nstatic void panel_pairs',
        '#include "panel4q8k.inc"\nstatic bool four_query = false;\n'
        'template<bool Nearest, bool FourQuery = false>\nstatic void panel_pairs')
    old = '            const int panel_end=start+std::min(limit-start,panel);\n            for (int n=0; n<count; ++n) {'
    text = replace_once(text, old, '''            const int panel_end=start+std::min(limit-start,panel);
            if constexpr (FourQuery) {
                panel_group4<Nearest>(states,count,pairs,first,s.step,cl,start,panel_end-start,scale);
            } else for (int n=0; n<count; ++n) {''')
    old = 'if (indexed && batch>0) {\n'
    text = replace_once(text, old, old + '''            if (four_query && batch==8 && panel==128) {
                if (nearest) panel_pairs<true,true>(q,out,classes,pairs,s,period,batch,panel,scale);
                else panel_pairs<false,true>(q,out,classes,pairs,s,period,batch,panel,scale);
                return;
            }
''')
    inc.write_text(text)
    unit = folder/'diagnostic.cpp'
    unit.write_text('''#include "pe.cpp"
extern "C" __declspec(dllexport) int choose_panel(int four) {
    pe_query_detail::four_query = four != 0;
    int rc = _putenv_s("PE_MASK_PARALLEL","0");
    return rc ? rc : _putenv_s("PE_QUERY_PANEL","8x128");
}
''')
    dll = folder/'diagnostic.dll'
    subprocess.run(['g++', *FLAGS, str(unit), '-o', str(dll)], check=True)
    listing = folder/'diagnostic.asm'
    with listing.open('w') as stream:
        subprocess.run(['objdump','-d','-C','-Mintel','--no-show-raw-insn',str(dll)],stdout=stream,check=True)
    return dict(dll_sha256=digest(dll), flags=FLAGS, compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],
                inputs={name:digest(folder/name) for name in ('pe.cpp','fused.cpp','pe_keys_heads.inc','pe_pool.hpp','pe_queries.inc','panel4q8k.inc','diagnostic.cpp')}, stock_queries_sha256=digest(ROOT/'pe_queries.inc'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(path, info):
    with path.open('x') as f:
        json.dump(info,f,indent=2)
        f.write('\n')


def run(folder, rounds, sizes, seed, output):
    os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', PE_LAYOUT='interleaved',
                      PE_MASK_PARALLEL='0', SDPA_KERNEL='qk12_pe')
    import numpy as np
    import candidate
    aff = Affinity()
    mask = (1<<20)-1 if rounds else (1<<2)
    if not aff.process(-1,mask):
        raise C.WinError(C.get_last_error())
    dll = folder/'diagnostic.dll'
    lib = C.CDLL(str(dll))
    candidate._bind_pe(lib)
    candidate._pe_library = lambda: lib
    lib.choose_panel.argtypes = [C.c_int]
    topo = (C.c_int*80)()
    workers = lib.pe_topology(topo,len(topo))
    cpus = list(topo)[:workers*4:4]
    if cpus != ([2] if not rounds else list(range(20))):
        raise RuntimeError(f'unexpected topology {cpus}')
    report = dict(dll_sha256=digest(dll), workers=cpus, seed=seed, rounds=rounds, PE_MASK_PARALLEL='0', cases=[])
    try:
        for length in sizes:
            arrays, mask = generate(np,seed,(1,1,length,length,64,64))
            if mask is None:
                mask = np.empty((length,length),dtype=bool)
                keys = np.arange(length)
                for phase in range(3):
                    mask[phase::3] = (keys+phase)%3 != 0
                mask[0] = False
            kwargs = dict(attn_mask=mask,is_causal=True)
            initial = fingerprints(arrays,mask)
            expected = reference(np,arrays,mask,'periodic')
            outputs = []
            errors = {}
            for mode_id, mode in enumerate(MODES):
                assert lib.choose_panel(mode_id) == 0
                with patch.object(candidate,'_native_stream_head',side_effect=AssertionError('unexpected serial fallback')):
                    out = candidate.sdpa(*arrays,**kwargs)
                check_output(np,out,expected,[0]); outputs.append(out)
                errors[mode] = float(np.max(np.abs(expected-out)))
            differences = int(np.count_nonzero(outputs[0].view('u4')!=outputs[1].view('u4')))
            rows = []
            rng = random.Random(seed)
            for block in range(rounds//2):
                first = rng.randrange(2)
                for order in ((first,1-first),(1-first,first)):
                    ns = {}
                    for m in order:
                        assert lib.choose_panel(m)==0
                        start = perf_counter_ns()
                        out = candidate.sdpa(*arrays,**kwargs)
                        ns[MODES[m]] = perf_counter_ns()-start
                        if not np.array_equal(out,outputs[m]):
                            raise AssertionError('result changed across repetitions')
                    rows.append(ns)
            assert initial==fingerprints(arrays,mask)
            case=dict(length=length,max_abs_error=errors,different_float32_elements=differences,
                      input_sha256=initial,ns=rows)
            if rows:
                ratios=[r[MODES[0]]/r[MODES[1]] for r in rows]
                case.update(median_ms={m:float(np.median([r[m] for r in rows]))/1e6 for m in MODES},
                            paired_speedup=float(np.median(ratios)),wins=sum(x>1 for x in ratios))
            print({k:v for k,v in case.items() if k not in ('input_sha256','ns')},flush=True)
            report['cases'].append(case)
    finally:
        lib.pe_shutdown()
    write_new(output,report)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('build','check','bench'))
    parser.add_argument('folder',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--sizes',nargs='+',type=int)
    parser.add_argument('--rounds',type=int,default=12)
    parser.add_argument('--seed',type=int,default=31001)
    args=parser.parse_args()
    if args.action=='build':
        write_new(args.folder/'build.json',build(args.folder)); return
    if not args.output or args.output.exists(): parser.error('supply a new --output path')
    if args.rounds<2 or args.rounds%2: parser.error('paired order requires a positive even round count')
    run(args.folder,args.rounds if args.action=='bench' else 0,args.sizes or ([2048,20480] if args.action=='bench' else [512,2048]),args.seed,args.output)


if __name__=='__main__': main()
