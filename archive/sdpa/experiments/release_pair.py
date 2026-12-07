"""Frozen v00/final, strictly alternating complete CPU calls; no build or elevation."""
import argparse
import hashlib
import json
import os
import platform
import statistics
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SRC = ROOT / '1'
MANIFEST = ROOT / 'archive/sdpa/results/release-c155-pmu-20261207-221435/manifest.json'
FINAL = 'native_batch_final'
EXPECTED = 'c1556486c63ef872485b23f29d618c3e6f14baf49c9729570a357b1d07c02de7'
BASELINE = 'e0cb177b7add1053a5b02a3769d6c2548d3c20c8be3e83ca30956ee051183f04'
STANDARD = {'shape_short64', 'mask_boolean_causal', 'shape_short_query', 'large_square1024',
            'finite_compensated', 'many_tail_bool', 'decode', 'heads_4x8'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    expected = dict(json.loads(MANIFEST.read_bytes())['sha256'], **{'baseline.py': BASELINE})
    if expected[FINAL + '.dll'] != EXPECTED:
        raise ValueError('Wrong release manifest')
    for name, value in expected.items():
        if sha(SRC / name) != value:
            raise ValueError(f'Frozen hash mismatch: {name}; do not benchmark')
    return expected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full', action='store_true', help='all 52 cases instead of 8 representative cases')
    p.add_argument('--out', type=Path, help='new JSON path (refuses to overwrite)')
    args = p.parse_args()
    if os.name != 'nt' or sys.version_info < (3, 12) or sys.flags.optimize:
        p.error('requires Windows x64, Python >=3.12 without -O')
    out = args.out or ROOT / 'repro-results' / f'pair-{datetime.now():%Y%m%d-%H%M%S-%f}.json'
    partial = out.with_suffix(out.suffix + '.partial')
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() or partial.exists():
        p.error(f'result or checkpoint already exists: {out}')
    hashes = verify()  # before importing any frozen binding or loading DLLs
    sys.path.insert(0, str(HERE))  # launcher uses -I
    import native_r4_compare as registry
    old, g = registry.old, registry.g
    bench = old.bench
    g.prepare(True)
    os.environ['OPENBLAS_DEFAULT_NUM_THREADS'] = '20'
    os.environ['SDPA_KERNEL'] = FINAL
    import numpy as np
    import baseline, candidate
    hw = bench.hardware_metadata()
    threads = bench.openblas_thread_limit(np)
    if hw.get('cpu_affinity') != list(range(20)) or threads != 20:
        raise RuntimeError('CPU 0-19 / OpenBLAS 20 not in effect')
    funcs = {'v00': baseline.sdpa, FINAL: candidate.sdpa}
    checks = dict(entry=g.batch_probe(np, candidate.sdpa), general=g.correctness(np, candidate.sdpa),
                  semantic=old.semantic_checks(np, candidate.sdpa))
    if checks['entry'] != FINAL + '.dll:sdpa_batch':
        raise RuntimeError(f'Unexpected DLL entry: {checks["entry"]}')
    all_cases = (*old.BASE, *old.DIRECTED, *registry.EXTRA)
    cases = [(ix, c) for ix, c in enumerate(all_cases) if args.full or c[0] in STANDARD]
    if len(cases) != (52 if args.full else len(STANDARD)):
        raise ValueError('case registry changed')
    drivers = [Path(__file__), ROOT/'reproduce.cmd', Path(registry.__file__), Path(old.__file__),
               Path(g.__file__), Path(bench.__file__)]
    data = dict(complete=False, suite='full52' if args.full else 'representative8', checks=checks,
                frozen_sha256=hashes, driver_sha256={f.relative_to(ROOT).as_posix():sha(f) for f in drivers},
                hardware=hw, os=platform.platform(), architecture=platform.machine(), python=sys.version,
                numpy=np.__version__, blas=np.__config__.CONFIG['Build Dependencies']['blas'],
                threads=threads, environment={k:os.environ[k] for k in (*bench.THREAD_VARS, 'OPENBLAS_DEFAULT_NUM_THREADS','SDPA_KERNEL')},
                warmup_count=2, measured_pairs=8, build='prebuilt; no compilation in this run', cases=[])
    def save():
        partial.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    partial.touch(exist_ok=False)
    print(f'{checks["entry"]}; {len(cases)} cases -> {out}', flush=True)
    for ix,c in cases:
        name, shape, kind, causal, zero = c
        row = dict(name=name, shape=shape, mask=kind, causal=causal, zero_fraction=zero, warmups=[], trials=[])
        for i in range(10):
            free = bench.available_memory()
            if not free or bench.memory_estimate(c,stride=2 if name=='stress_strided128' else 1) >= min(free*.75,free-(2<<30)):
                raise MemoryError(f'Insufficient available memory: {name}')
            seed = old.SEED + 100*ix + i
            arrays, opts = old.inputs(np,c,seed)
            mask = opts['attn_mask']; inputs = arrays if mask is None else (*arrays,mask)
            signature = [g.digest(np,x) for x in inputs]
            ref, empty = old.reference(np,arrays,opts,shape)
            order = tuple(funcs) if (ix+i)%2 == 0 else tuple(reversed(funcs))
            trial = dict(seed=seed, order=order, input_sha256=signature, ns={}, max_abs_error={})
            for mode in order:
                fn = funcs[mode]
                start = perf_counter_ns(); y = fn(*arrays, **opts); elapsed = perf_counter_ns()-start
                bench.check_output(np,y,ref,())
                if np.any(y[np.broadcast_to(empty,y.shape[:-1])] != 0):
                    raise ValueError(f'{mode}: nonzero fully masked row')
                if signature != [g.digest(np,x) for x in inputs]:
                    raise ValueError(f'{mode}: input changed')
                trial['ns'][mode] = elapsed
                trial['max_abs_error'][mode] = float(np.max(np.abs(y-ref)))
                del y
            row['scale'] = opts['scale']
            row['qkv_byte_strides'] = [x.strides for x in arrays]
            (row['warmups'] if i<2 else row['trials']).append(trial)
            del ref, empty, arrays, opts, inputs, mask
        med = {m:statistics.median(t['ns'][m] for t in row['trials'])/1e6 for m in funcs}
        row.update(median_ms=med, speedup=med['v00']/med[FINAL]); data['cases'].append(row); save()
        print(f'{name}: v00 {med["v00"]:.4f} ms, final {med[FINAL]:.4f} ms',flush=True)
    verify()
    data['complete'] = True; save(); partial.rename(out)
    print(f'PASS: {out.resolve()}')


if __name__ == '__main__':
    main()
