"""Compare complete periodic SDPA calls on one CV pool, using resident inputs."""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import tempfile
from time import perf_counter_ns

from build_pe_tiles import ROOT, cv_header
from bench_pe import Affinity
from bench_pe_100x import bind_cv, generate, reference
from bench_sdpa import check_output


def build(folder):
    (folder / 'pe_pool.hpp').write_text(cv_header())
    for name in ('pe.cpp', 'pe_keys_heads.inc', 'pe_queries.inc', 'fused.cpp', 'pe_tiles.inc'):
        shutil.copyfile(ROOT / name, folder / name)
    # Extend only the diagnostic tile export to the larger aligned square.
    tile = folder / 'pe_tiles.inc'
    tile_source = tile.read_text().replace('length != 2048', '(length != 2048 && length != 20480)')
    tile.write_text(tile_source.replace('(PTRDIFF_MAX - 2047) / 2047', '(PTRDIFF_MAX - 20479) / 20479'))
    inc = folder / 'pe_queries.inc'
    source = inc.read_text()
    anchor = 'prefix.data(),e_percent);'
    if source.count(anchor) != 1:
        raise ValueError('expected one weighted compute dispatch')
    inc.write_text(source.replace(anchor, 'prefix.data(),weight_override ? weight_override : e_percent);'))
    unit = folder / 'panels.cpp'
    unit.write_text('''#define PE_PANEL_TILE_CONTROL 1
static thread_local int weight_override;
#include "pe.cpp"
#include "pe_tiles.inc"
extern "C" __declspec(dllexport) void choose_panel(const char* mode) {
    const char* weight = strstr(mode, "@w");
    weight_override = weight ? atoi(weight+2) : 0;
    _putenv_s("PE_QUERY_PANEL", mode);
    _putenv_s("PE_MASK_PARALLEL", strstr(mode, "+mask") ? "1" : "0");
    _putenv_s("PE_TILE_SHAPE", "512x256");
    _putenv_s("PE_TILE_PANEL", strcmp(mode, "tiles-panel")==0 ? "1" : "");
}
''')
    dll = folder / 'panels.dll'
    subprocess.run(['g++', '-std=c++20', '-O3', '-mavx2', '-mfma', '-mstackrealign', '-shared', '-pthread', '-static', '-Wno-ignored-attributes', str(unit), '-o', str(dll)], check=True)
    return dll


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--sizes', nargs='+', type=int, default=[2048, 20480])
    p.add_argument('--key-length', type=int, help='override K for rectangular cases')
    p.add_argument('--period', type=int, default=3)
    p.add_argument('--modes', nargs='+', default=['off', '4x32', '4x128', '8x32', '8x128', 'tiles'])
    p.add_argument('--rounds', type=int, default=12)
    p.add_argument('--seed', type=int, default=31001)
    args = p.parse_args()
    if args.output.exists():
        p.error('new output required')
    if 'off' not in args.modes or args.rounds < 1 or not 2 <= args.period <= 8:
        p.error('require off control, positive rounds and period in [2,8]')
    if args.key_length and any(n > args.key_length for n in args.sizes):
        p.error('the rectangular reference requires Q length <= K length')
    if any(m.startswith('tiles') for m in args.modes):
        if args.key_length or any(n not in (2048, 20480) for n in args.sizes):
            p.error('tile diagnostics support the two calibrated square sizes')
    os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', PE_LAYOUT='interleaved')
    import numpy as np
    import candidate
    aff = Affinity()
    assert aff.process(-1, (1 << 20)-1)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        path = build(folder)
        lib = C.CDLL(str(path))
        bind_cv(lib)
        lib.choose_panel.argtypes = [C.c_char_p]
        ptr = C.c_void_p
        lib.pe_tile_square.argtypes = [ptr]*4+[C.c_ssize_t,C.c_int,C.c_double,ptr,ptr]
        topology = (C.c_int*80)()
        assert lib.pe_topology(topology,80)==20 and list(topology)[::4]==list(range(20))
        candidate._pe_library = lambda: lib
        inputs = [p for p in folder.iterdir() if p.suffix in ('.cpp', '.hpp', '.inc')]
        fingerprints = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
        report = dict(dll_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), sources=fingerprints,
                      topology=list(topology), seed=args.seed, cases=[])
        # For the extended tile experiment use the normal public entry with only its size guard extended.
        def tile(q,k,v,mask,causal,factor,out):
            assert causal and mask.strides[-1]==1 and q.shape==k.shape==v.shape
            assert lib.pe_tile_square(q.ctypes.data,k.ctypes.data,v.ctypes.data,mask.ctypes.data,mask.strides[-2],q.shape[2],factor,out.ctypes.data,None)==1
            return True
        candidate._tile_dispatch = tile
        for length in args.sizes:
            lk=args.key_length or length
            arrays, mask = generate(np,args.seed,(1,1,length,lk,64,64))
            if mask is None or args.period!=3:
                mask=np.empty((length,lk),dtype=bool); keys=np.arange(lk)
                for phase in range(args.period): mask[phase::args.period]=(keys+phase)%args.period!=0
                mask[0]=False
            ref=reference(np,arrays,mask,'periodic')
            rows = []
            rng = random.Random(args.seed)
            modes = args.modes.copy()
            golden = None
            for round_id in range(-2, args.rounds):
                if round_id <= 0 or round_id % len(modes) == 0:
                    rng.shuffle(modes)
                else:
                    modes = modes[1:] + modes[:1]
                trial = {}
                for mode in modes:
                    lib.choose_panel(mode.encode())
                    tiled = mode.startswith('tiles')
                    os.environ['SDPA_KERNEL'] = 'qk12_pe_tiles' if tiled else 'qk12_pe'
                    start = perf_counter_ns()
                    out = candidate.sdpa(*arrays, attn_mask=mask, is_causal=True)
                    trial[mode] = perf_counter_ns() - start
                    if round_id < 0 or tiled:
                        check_output(np, out, ref, [0])
                    if not tiled:
                        digest = hashlib.sha256(out).digest()
                        if golden is None:
                            golden = digest
                        assert digest == golden
                if round_id >= 0:
                    rows.append(trial)
            stats = {}
            for mode in modes:
                ms = [r[mode] / 1e6 for r in rows]
                speedup = [r['off'] / r[mode] for r in rows]
                stats[mode] = dict(median_ms=float(np.median(ms)), paired=float(np.median(speedup)))
            print(length, stats, flush=True)
            report['cases'].append(dict(length=length, keys=lk, period=args.period, stats=stats, ns=rows))
        lib.pe_shutdown()
        import _ctypes
        _ctypes.FreeLibrary(lib._handle)
    args.output.write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__': main()
