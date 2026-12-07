"""Periodic causal query-split diagnosis on the fixed CPU 0..19 CV pool.

  python -B 1/experiments/profiling/probe_pe_square_phases.py build --manifest 1/results/square-build.json
  python -B 1/experiments/profiling/probe_pe_square_phases.py run --manifest 1/results/square-build.json --output 1/results/square-run.json

Build only compiles, loads the exports and checks the topology. Run keeps all
input preparation, FP64 checks, tracing readback and hashing outside wall time.
The cluster/lane rotation moves compute slices only. The physical workers,
validation ranges, pack slices, arithmetic and input addresses stay fixed.
"""
import argparse
import ctypes as C
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import random
import shutil
from statistics import median
import subprocess
import tempfile
from time import perf_counter_ns
from unittest.mock import patch as substitute

from _paths import PROFILING, ROOT
from bench_pe import Affinity, fingerprints
from bench_pe_100x import bind_cv, generate, reference
from bench_sdpa import THREAD_VARS, check_output
from build_pe_tiles import cv_header
from probe_pe_broadcast import SOURCES, patch

FLAGS = '-std=c++20 -O3 -mavx2 -mfma -mstackrealign -shared -pthread -static -Wno-ignored-attributes'.split()
RUNTIME = ('candidate.py', 'bench_pe_100x.py', 'bench_pe_tiles.py', 'bench_pe.py', 'bench_sdpa.py',
           'build_pe_tiles.py', (PROFILING / 'probe_pe_broadcast.py').relative_to(ROOT).as_posix(),
           Path(__file__).resolve().relative_to(ROOT).as_posix())
PHASES = ('validate', 'query', 'first_row', 'period_scan', 'selected_keys', 'kv_allocate',
          'pack_boundaries', 'pair_prefix_plan', 'compute_boundaries', 'pack_dispatch', 'compute_dispatch')
WORKER = ('validate_enter', 'validate_leave', 'pack_enter', 'pack_leave', 'compute_enter',
          'compute_leave', 'logical_slice', 'begin', 'end', 'step')
META = ('period', 'start_row', 'pairs', 'tiles', 'kv_bytes', 'effective_weight_pct')
Long = C.c_int64

# Each hook has a single caller. Workers write disjoint cache-aligned slots.
# Stage timers are on the caller and callback QPC intervals are nested in dispatch.
HOOK = r'''
namespace diag {
static int weight_override, cluster_shift, lane_shift;
extern "C" __declspec(dllexport) void square_config(int w, int c, int l) {
    weight_override=w; cluster_shift=c; lane_shift=l;
}
static int source(int w) {
    if (w<8) return w;
    return 8 + 4*((((w-8)/4)+cluster_shift)%3) + ((w-8+lane_shift)%4);
}
#ifdef SQUARE_TRACE
static int64_t tick() { LARGE_INTEGER t; QueryPerformanceCounter(&t); return t.QuadPart; }
struct alignas(64) Slot { int64_t field[10]; };
static Slot slot[20];
static int64_t durations[11], meta[6];
struct Timer {
    int id; int64_t begin;
    explicit Timer(int i): id(i), begin(tick()) {}
    ~Timer() { durations[id] += tick()-begin; }
};
#define TIMED(id, ...) { diag::Timer timer(id); __VA_ARGS__; }
#define STAMP(w, col) diag::slot[w].field[col]=diag::tick()
#define TRACE(...) __VA_ARGS__
extern "C" __declspec(dllexport) int64_t square_read(int64_t* out) {
    out=std::copy_n(durations,11,out); out=std::copy_n(meta,6,out);
    for (const auto& s:slot) out=std::copy_n(s.field,10,out);
    LARGE_INTEGER hz; QueryPerformanceFrequency(&hz); return hz.QuadPart;
}
#else
#define TIMED(id, ...) { __VA_ARGS__; }
#define STAMP(w, col) ((void)0)
#define TRACE(...)
#endif
}
'''


def instrument(folder):
    cpp = folder/'pe.cpp'
    text = patch(cpp.read_text(), '#include "pe_queries.inc"', HOOK + '\n#include "pe_queries.inc"')
    text = patch(text, '        if (nq + 2*nk', '''        TRACE(std::fill_n(diag::durations,11,0); std::fill_n(diag::meta,6,0);
              for(auto& s:diag::slot) std::fill_n(s.field,10,0); diag::Timer validation(0);)
        if (nq + 2*nk''')
    text = patch(text, '            auto cover', '            STAMP(w,0);\n            auto cover')
    text = patch(text, '        });', '            STAMP(w,1);\n        });')
    cpp.write_text(text)
    inc = folder/'pe_queries.inc'
    text = inc.read_text()
    # This diagnostic explicitly selects the original serial matcher.
    period_lines = [line for line in text.splitlines() if line.startswith('    int period = ')
                    and line.endswith('mask_period(base,rs,lq-start,lk);')]
    if len(period_lines) != 1:
        raise RuntimeError('expected one period detection assignment')
    period_line, = period_lines
    period_expr = period_line.split(' = ', 1)[1].removesuffix(';')
    replacements = (
        ('    start = std::none_of(mask,mask+lk,[](uint8_t b){return b!=0;});',
         '    TIMED(2, start = std::none_of(mask,mask+lk,[](uint8_t b){return b!=0;}));'),
        (period_line, f'    int period; TIMED(3, period=({period_expr}));'),
        ('    int64_t total = 0;', '    TRACE(diag::Timer selected(4);)\n    int64_t total = 0;'),
        ('    Class classes[8];', '    TRACE(diag::Timer query(1);)\n    Class classes[8];'),
        ('            cl.keys.reset', '            TIMED(5, cl.keys.reset'),
        ('            cl.pack_slices=pool.boundaries(blocks,nullptr);',
         '''            );
            TRACE(diag::meta[4] += int64_t(blocks)*16*64*(sizeof(double)+(indexed?sizeof(float):0));)
            TIMED(6, cl.pack_slices=pool.boundaries(blocks,nullptr));'''),
        ('        int seen=0;', '        TRACE(diag::Timer pair_plan(7);)\n        int seen=0;'),
        ('    auto compute=pool.boundaries(int(prefix.size()-1),prefix.data(),e_percent);',
         '''    int weight=diag::weight_override ? diag::weight_override : e_percent;
    std::vector<pe::Slice> compute;
    TIMED(8, compute=pool.boundaries(int(prefix.size()-1),prefix.data(),weight));
    TRACE(diag::meta[0]=period; diag::meta[1]=start; diag::meta[2]=pairs.size();
          diag::meta[3]=prefix.back(); diag::meta[5]=weight;)'''),
        ('    pool.run([&](int w){\n        for (int c=',
         '    TIMED(9, pool.run([&](int w){\n        STAMP(w,2);\n        for (int c='),
        ('    });\n    pool.run([&](int w){',
         '        STAMP(w,3);\n    }));\n    TIMED(10, pool.run([&](int w){\n        STAMP(w,4);'),
        ('        auto s=compute[w];', '''        int id=diag::source(w); auto s=compute[id];
        TRACE(auto* f=diag::slot[w].field; f[6]=id; f[7]=s.begin; f[8]=s.end; f[9]=s.step;)'''),
        ('    });\n    return 1;', '        STAMP(w,5);\n    }));\n    return 1;'),
    )
    for old, new in replacements:
        text = patch(text, old, new)
    inc.write_text(text)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def new_json(path, data):
    with path.open('x', encoding='utf8') as out:
        json.dump(data, out, separators=(',', ':'), allow_nan=False)
        out.write('\n')


def pin():
    affinity = Affinity()
    wanted = (1 << 20) - 1
    if affinity.masks()[0] & wanted != wanted or not affinity.process(-1, wanted):
        raise RuntimeError('CPU 0..19 unavailable')
    if affinity.masks()[0] != wanted:
        raise RuntimeError('unexpected effective process affinity')


def load(path, mode):
    lib = C.CDLL(str(path))
    bind_cv(lib)
    if mode != 'control':
        lib.square_config.argtypes = [C.c_int]*3
        lib.square_config.restype = None
    if mode == 'trace':
        lib.square_read.argtypes = [C.POINTER(Long)]
        lib.square_read.restype = Long
    topology = (C.c_int*80)()
    expected = [(i, i if i < 8 else 8+(i-8)//4, 0 if i < 8 else (i-8)%4, int(i >= 8)) for i in range(20)]
    if lib.pe_topology(topology, 80) != 20 or list(topology) != [x for row in expected for x in row]:
        lib.pe_shutdown()
        raise RuntimeError('rotation requires CPU 0..7 P and three consecutive four-E L2 clusters on CPU 8..19')
    return lib, expected


def build(manifest):
    pin()  # Compiler processes inherit the same budget.
    directory = Path(tempfile.mkdtemp(prefix='pe_square_cv_'))
    src = directory/'src'
    src.mkdir()
    for name in SOURCES:
        if name != 'pe_pool.hpp':
            shutil.copyfile(ROOT/name, src/name)
    (src/'pe_pool.hpp').write_text(cv_header())
    source_sha = {name: digest(src/name) for name in SOURCES}
    binaries = {}
    for mode in ('control', 'sweep', 'trace'):
        if mode == 'sweep':
            instrument(src)
        dll = directory/(mode+'.dll')
        flags = ['-DSQUARE_TRACE'] if mode == 'trace' else []
        subprocess.run(['g++', *FLAGS, *flags, str(src/'pe.cpp'), '-o', str(dll)], check=True)
        lib, topology = load(dll, mode)
        if lib.pe_shutdown() != 0:
            raise RuntimeError('CV shutdown failed')
        binaries[mode] = dict(path=str(dll), sha256=digest(dll))
    report = dict(status='compiled; topology and ABI checked; no SDPA calls', topology=topology,
                  compiler=subprocess.check_output(['g++', '--version'], text=True).splitlines()[0],
                  flags=FLAGS, trace_define='SQUARE_TRACE', cv_sources_sha256=source_sha,
                  instrumented_sources_sha256={name: digest(src/name) for name in SOURCES},
                  runtime_sha256={name: digest(ROOT/name) for name in RUNTIME}, binaries=binaries)
    new_json(manifest, report)
    print(directory)


def make_case(np, n, seed):
    arrays, mask = generate(np, seed, (1, 1, n, n, 64, 64))
    if mask is None:
        mask = np.empty((n, n), dtype=bool)
        keys = np.arange(n)
        for r in range(3):
            mask[r::3] = (keys+r)%3 != 0
        mask[0] = False
    # Production orders pairs by class and takes one 16-key tile for every
    # rounded-up maximum visible key count in the two rows of each pair.
    costs = []
    for first in (1, 2, 3):
        selected = np.flatnonzero(mask[first])
        rows = np.arange(first, n, 6)
        last = np.where(rows+3 < n, rows+3, rows)
        costs.extend((np.searchsorted(selected, last, side='right')+15)//16)
    return arrays, mask, np.array(costs, dtype='int64')


def unpack(np, lib, costs, config):
    buf = (Long*(len(PHASES)+len(META)+20*len(WORKER)))()
    hz = lib.square_read(buf)
    d = dict(zip(PHASES, buf[:len(PHASES)]))
    off = len(d)
    meta = dict(zip(META, buf[off:off+len(META)]))
    workers = np.array(buf[off+len(META):]).reshape(20, len(WORKER))
    w, cluster, lane = config
    if hz <= 0 or meta['period'] != 3 or meta['start_row'] != 1 or meta['effective_weight_pct'] != w:
        raise RuntimeError(f'unexpected native query route or weight: {meta}')
    if meta['pairs'] != len(costs) or meta['tiles'] != int(costs.sum()):
        raise RuntimeError('reference pair or tile count mismatch')
    seen = np.zeros(len(costs), dtype=bool)
    tiles = []
    for physical, row in enumerate(workers):
        source, begin, end, step = row[-4:]
        expected = physical if physical < 8 else 8+4*((((physical-8)//4)+cluster)%3)+(physical-8+lane)%4
        if source != expected or not (0 <= begin <= end <= len(seen)) or step != (1 if physical < 8 else 4):
            raise RuntimeError('incorrect logical slice')
        if np.any(seen[begin:end:step]):
            raise RuntimeError('overlapping worker slices')
        seen[begin:end:step] = True
        tiles.append(int(costs[begin:end:step].sum()))
    if not seen.all() or min(d.values()) < 0 or np.any(workers[:, 5] <= workers[:, 4]):
        raise RuntimeError('incomplete trace')
    return dict(hz=hz, ticks=d, meta=meta, workers=workers.tolist(), worker_tiles=tiles)


def measure(np, candidate, libraries, n, seed, args):
    arrays, mask, costs = make_case(np, n, seed)
    hashes = fingerprints(arrays, mask)
    ref = reference(np, arrays, mask, 'periodic')
    default = 29 if int(costs.sum()) >= (1 << 17) else 40
    base = (default, 0, 0)
    samples = []
    golden = None

    def call(mode, config):
        nonlocal golden
        lib = libraries[mode]
        if mode != 'control':
            lib.square_config(*config)
        with substitute.object(candidate, '_pe_library', lambda: lib):
            start = perf_counter_ns()
            out = candidate.sdpa(*arrays, attn_mask=mask, is_causal=True)
            ns = perf_counter_ns()-start
        if golden is None:
            check_output(np, out, ref, [0])
            golden = sha256(out).hexdigest()
        elif sha256(out).hexdigest() != golden:
            raise RuntimeError('output differs from FP64-checked CV control')
        return ns

    call('control', base)
    rng = random.Random(seed+n)
    experiments = {'weights': [(w, 0, 0) for w in sorted(set([default, *args.weights]))]}
    if n == 20480:
        experiments['rotation'] = [(default, c, l) for c, l in product(range(3), range(4))]
    for experiment, configs in experiments.items():
        # One original control in every round. Sweep has the same hooks compiled
        # out; its end-to-end measurements can rank configurations without QPC.
        variants = [('control', base)] + list(product(('sweep', 'trace'), configs))
        for variant in variants:
            call(*variant)
        for r in range(args.rounds):
            rng.shuffle(variants)
            for position, (mode, config) in enumerate(variants):
                ns = call(mode, config)
                row = dict(experiment=experiment, round=r, position=position, mode=mode, config=config, wall_ns=ns)
                if mode == 'trace':
                    row.update(unpack(np, libraries[mode], costs, config))
                samples.append(row)
    if hashes != fingerprints(arrays, mask):
        raise RuntimeError('inputs changed')
    return dict(n=n, seed=seed, input_sha256=hashes, output_sha256=golden, default_weight_pct=default,
                samples=samples, summary=summarize(samples))


def summarize(samples):
    controls = {(r['experiment'], r['round']): r['wall_ns'] for r in samples if r['mode'] == 'control'}
    results = []
    for experiment, mode, config in sorted({(r['experiment'], r['mode'], r['config']) for r in samples}):
        rows = [r for r in samples if (r['experiment'], r['mode'], r['config']) == (experiment, mode, config)]
        result = dict(experiment=experiment, mode=mode, config=config,
                      wall_ms=median(r['wall_ns']/1e6 for r in rows),
                      paired_control_over_variant=median(controls[experiment,r['round']]/r['wall_ns'] for r in rows))
        if mode == 'trace':
            result['phase_ms'] = {k: median(r['ticks'][k]*1000/r['hz'] for r in rows) for k in PHASES}
            result['native_query_other_ms'] = median((r['ticks']['query']-sum(r['ticks'][k] for k in PHASES[2:]))*1000/r['hz'] for r in rows)
            result['outside_native_ms'] = median(r['wall_ns']/1e6-(r['ticks']['query']+r['ticks']['validate'])*1000/r['hz'] for r in rows)
            result['E_minus_P_finish_ms'] = median((max(w[5] for w in r['workers'][8:])-max(w[5] for w in r['workers'][:8]))*1000/r['hz'] for r in rows)
            result['physical_e_clusters'] = []
            for first in (8, 12, 16):
                rates, tails = [], []
                for r in rows:
                    workers = r['workers'][first:first+4]
                    duration = max(w[5] for w in workers)-min(w[4] for w in workers)
                    rates.append(sum(r['worker_tiles'][first:first+4])*r['hz']/duration/1000)
                    tails.append((max(w[5] for w in r['workers'])-max(w[5] for w in workers))*1000/r['hz'])
                result['physical_e_clusters'].append(dict(cpu_first=first, source_cluster=(workers[0][6]-8)//4,
                                                           tiles_per_ms=median(rates), ms_before_last_finish=median(tails)))
        results.append(result)
    return results


def run(args):
    pin()
    for variable in THREAD_VARS:
        os.environ[variable] = '1'
    os.environ.update(PE_MASK_PARALLEL='0', PE_QUERY_PANEL='off')
    os.environ.update(PE_LAYOUT='interleaved', SDPA_KERNEL='qk12_pe')
    import numpy as np
    import candidate
    manifest = json.loads(args.manifest.read_text(encoding='utf8'))
    for name, expected in manifest['runtime_sha256'].items():
        if digest(ROOT/name) != expected:
            raise RuntimeError(f'{name} changed since build')
    libs = {}
    try:
        for mode, spec in manifest['binaries'].items():
            path = Path(spec['path'])
            if digest(path) != spec['sha256']:
                raise RuntimeError(f'{path} changed since build')
            libs[mode], _ = load(path, mode)
        cases = []
        for seed, n in product(args.seeds, args.sizes):
            print(f'size {n}, seed {seed}', flush=True)
            cases.append(measure(np, candidate, libs, n, seed, args))
        new_json(args.output, dict(manifest=manifest, rounds=args.rounds, warmups_per_variant=1,
                                   config_fields=['E weight percent', 'E cluster shift', 'E lane shift'],
                                   worker_fields=WORKER, timebase='QPC ticks; wall_ns uses perf_counter_ns', cases=cases))
    finally:
        for lib in libs.values():
            lib.pe_shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('build')
    prep.add_argument('--manifest', required=True, type=Path)
    bench = sub.add_parser('run')
    bench.add_argument('--manifest', required=True, type=Path)
    bench.add_argument('--output', required=True, type=Path)
    bench.add_argument('--sizes', type=int, nargs='+', default=[2048, 4096, 8192, 16384, 20480])
    bench.add_argument('--weights', type=int, nargs='+', default=[25, 29, 33, 36, 40, 45])
    bench.add_argument('--seeds', type=int, nargs='+', default=[9040, 9041])
    bench.add_argument('--rounds', type=int, default=6)
    args = parser.parse_args()
    target = args.manifest if args.command == 'build' else args.output
    if target.exists() or not target.parent.is_dir():
        parser.error('supply a new output filename in an existing directory')
    if args.command == 'build':
        os.environ['PE_LAYOUT'] = 'interleaved'
        build(target)
    else:
        if args.rounds < 1 or any(n < 512 or n%32 for n in args.sizes) or any(not 1 <= w <= 100 for w in args.weights):
            parser.error('positive rounds, square sizes >=512 divisible by 32, and weights 1..100 required')
        run(args)


if __name__ == '__main__':
    main()
