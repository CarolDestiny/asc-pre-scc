"""Compare archived R2 and built R3 via candidate.sdpa (no build or DLL copies).
Default: untimed correctness only. --quick-bench NEW.json or --bench NEW.json:
CPU0-19/OpenBLAS20, two warmup pairs and six measured pairs per case.
"""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import native_general_check as general

bench = general.bench
ROOT, SRC = general.ROOT, general.SRC
R2 = ROOT / 'local-archive/native_batch_r2_961e83377fa2.dll'
R3 = SRC / 'native_batch.dll'
R2_HASH = '961e83377fa297a83a5c021f57050c5fbdafe7d5edbbfba1bd98eaa9d030f241'
MODES = ('r2', 'r3')
BASE = (*bench.CASES, *bench.STRESS_CASES, *general.SPECIAL)
DIRECTED = (
    ('sparse_additive_block', (1, 4, 1024, 1024, 64, 64), 'add_block', False, 0),
    ('sparse_additive_random_causal', (2, 3, 257, 521, 67, 39), 'add_swapped', True, 0),
    ('finite_large_negative', (1, 4, 1024, 1024, 64, 64), 'finite_block', False, 0),
    ('finite_compensated', (2, 3, 41, 257, 16, 9), 'compensated', False, 0),
)
SEED = general.SEED


def manifest():
    files = (R2, R3, SRC/'candidate.py', SRC/'_native_batch.py', Path(bench.__file__),
             Path(general.__file__), Path(__file__).resolve())
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def libraries():
    """Use production's loaded R3 prototype and BLAS for both. Switch *only* its
    cached binding, outside the timer; candidate.sdpa and descriptors stay identical.
    Keep both handles alive (the DLLs own separate persistent worker pools).
    """
    import _native_batch as binding
    r3 = binding._library()
    r3_fn, gemm, dll, blas = r3
    if Path(dll._name).resolve() != R3:
        raise RuntimeError(f'unexpected production DLL: {dll._name}')
    old = ctypes.CDLL(str(R2))
    f = old.sdpa_batch
    f.argtypes, f.restype = r3_fn.argtypes, r3_fn.restype
    if old._handle == dll._handle:
        raise RuntimeError('R2 and R3 resolved to the same module')
    r2 = (f, gemm, old, blas)
    return binding, {'r2': lambda: r2, 'r3': lambda: r3}


def inputs(np, case, seed):
    name, shape, kind, causal, zero = case
    b, h, m, n, d, dv = shape
    arrays = bench.generate_inputs(np, seed, shape, zero, 2 if name == 'stress_strided128' else 1)
    scale = None
    if kind in ('add_block', 'finite_block'):
        i, j = np.ogrid[:m, :n]
        kept = i//16 == j//16
        mask = np.where(kept, ((i+j)%7-3)*0.25,
                        -np.inf if kind == 'add_block' else -10000.).astype('f4')
        mask[0] = -np.inf
    elif kind == 'add_swapped':
        rng = np.random.default_rng(seed)
        # Batch broadcast, per-head data, negative key stride and swapped endian.
        mask = np.full((1, h, m, n), -np.inf, dtype='>f2')[..., ::-1]
        inds = rng.integers(n, size=(1, h, m, 9))
        np.put_along_axis(mask, inds, rng.integers(-8, 9, inds.shape)*0.25, axis=-1)
        mask[:, :, 0] = -np.inf
    elif kind == 'compensated':
        q, k, v = arrays
        q.fill(10.); k.fill(0.)
        k[..., -1, :] = 10.
        # Last key wins despite -10000: 16*10*10*10 - 10000 = 6000.
        mask = np.full(n, -10000., dtype='>f8')[::-1]
        mask[0] = 0.
        scale = 10.
    else:
        mask = bench.generate_mask(np, m, n, kind, seed)
    return arrays, dict(attn_mask=mask, is_causal=causal, scale=scale)


def reference(np, arrays, opts, shape):
    mask, causal, scale = opts['attn_mask'], opts['is_causal'], opts['scale']
    if mask is None or mask.ndim <= 2:
        if mask is not None:
            mask = np.broadcast_to(mask, shape[2:4])
        allowed = bench.allowed_positions(np, shape, mask, causal)
        return (bench.performance_reference(np, *arrays, mask, allowed, scale=scale),
                ~allowed.any(axis=-1))
    # bench's performance oracle expects a shared 2-D mask. Slice without
    # materializing a broadcast copy, including head-dependent empty rows.
    b, h, m, n, d, dv = shape
    masks = np.broadcast_to(mask, (b,h,m,n))
    out = np.empty((b,h,m,dv), dtype='f8')
    empty = np.empty((b,h,m), dtype=bool)
    for i, j in np.ndindex(b,h):
        sub = masks[i,j]
        allowed = bench.allowed_positions(np, shape, sub, causal)
        empty[i,j] = ~allowed.any(axis=-1)
        slices = (a[i:i+1,j:j+1] for a in arrays)
        out[i,j] = bench.performance_reference(np, *slices, sub, allowed, scale=scale)[0,0]
    return out, empty


def semantic_checks(np, fn):
    """Hand-computed oracles (not R2 output), plus causal-tail rejection."""
    checks = []
    q, k, v = bench.generate_inputs(np, SEED, (2, 3, 5, 65, 16, 2))
    q.fill(10); k.fill(0); v.fill(-2)
    k[..., -1, :] = 10; v[..., -1, :] = 6
    # The whole final key tile can look prunable from its bias alone. Net
    # scores are +6000 (wins) or 0 (ties key 0) depending on the scale.
    for dt in ('>f2', '>f4', '>f8'):
        mask = np.full((1, 3, 5, 65), -np.inf, dtype=dt)[..., ::-1]
        mask[..., 0] = 0; mask[..., -1] = -10000
        mask[:, 1, 1, :] = -np.inf
        mask[:, 2, 2, 0] = -np.inf  # only finite key has a large negative bias
        for scale, val in ((10., 6.), (6.25, 2.)):
            want = np.full((2,3,5,2), val, dtype='f8')
            want[:,1,1] = 0; want[:,2,2] = 6
            actual = fn(q,k,v,attn_mask=mask,scale=scale)
            bench.check_output(np, actual, want, ())
            if np.any(actual[:,1,1] != 0):
                raise AssertionError('head-specific empty row not exactly zero')
            checks.append(f'{dt}:compensated:{scale}')
        # Entire mask blocked vs entire mask finite with the same offset.
        for bias, val in ((-np.inf, 0.), (-10000., (-2.*64+6)/65)):
            got = fn(q,k,v,attn_mask=np.array(bias,dtype=dt),scale=0.)
            bench.check_output(np, got, np.full(got.shape, val), range(5) if val == 0 else ())
            checks.append(f'{dt}:constant:{bias}')
        # Correct implementations validate even physically present but
        # causally unreachable columns of a sparse additive mask and K/V.
        mask.fill(-np.inf); mask[..., 0] = 0
        for a, slot, bads, label in ((mask, (0,2,4,64), (np.nan,np.inf,10016.,-10016.), 'mask'),
                                     (k, (1,2,64,15), (np.nan,), 'k'),
                                     (v, (1,2,64,1), (np.inf,), 'v')):
            old = a[slot]
            for bad in bads:
                a[slot] = bad
                try:
                    fn(q,k,v,attn_mask=mask,is_causal=True)
                except ValueError:
                    checks.append(f'{dt}:invalid-tail:{label}:{bad}')
                else:
                    raise AssertionError(f'accepted {dt} cropped {label} tail {bad}')
                finally:
                    a[slot] = old
    return checks


def trial(np, fn, binding, loaders, case, seed, order, measured):
    stride = 2 if case[0] == 'stress_strided128' else 1
    free, estimate = bench.available_memory(), bench.memory_estimate(case, stride=stride)
    if free is None or estimate > min(.75*free, free-(2<<30)):
        raise MemoryError(f'{case[0]}: need {estimate}, available {free}; not skipping')
    arrays, opts = inputs(np, case, seed)
    mask = opts['attn_mask']
    supplied = arrays if mask is None else (*arrays, mask)
    hashes = [general.digest(np, a) for a in supplied]
    ref, empty = reference(np, arrays, opts, case[1])
    outputs, times = {}, {}
    for mode in order:
        binding._library = loaders[mode]
        if measured:
            start = perf_counter_ns()
            got = fn(*arrays, **opts)
            times[mode] = perf_counter_ns() - start
        else:
            got = fn(*arrays, **opts)
        outputs[mode] = got
    errors = {}
    for mode, got in outputs.items():
        bench.check_output(np, got, ref, ())
        if np.any(got[np.broadcast_to(empty, got.shape[:-1])] != 0):
            raise AssertionError(f'{mode}: empty row not exactly zero')
        errors[mode] = float(np.max(np.abs(got-ref)))
    if hashes != [general.digest(np, a) for a in supplied]:
        raise AssertionError('modified input during pair')
    return dict(seed=seed, order=order, latency_ns=times, input_sha256=hashes, max_abs=errors)


def benchmark(np, fn, binding, loaders, out, quick, data):
    partial = out.with_name(out.name + '.partial')
    tmp = partial.with_name(partial.name + '.tmp')
    with partial.open('x', encoding='utf8') as f:
        json.dump(data, f)

    def save():
        with tmp.open('x', encoding='utf8') as f:
            json.dump(data, f, indent=2, allow_nan=False)
        tmp.replace(partial)

    try:
        for ix, case in enumerate((*BASE, *DIRECTED)):
            name, shape, kind, causal, zero = case
            if quick and ix < len(BASE) and name not in general.QUICK:
                continue
            row = dict(name=name, shape=shape, mask=kind, causal=causal, zero_fraction=zero,
                       stride=2 if name=='stress_strided128' else 1,
                       scale=10. if kind=='compensated' else None, warmups=[], trials=[])
            data['cases'].append(row)
            for i in range(8):
                seed = SEED + 100*ix + i
                order = MODES if (ix+i)%2 == 0 else MODES[::-1]
                try:
                    raw = trial(np, fn, binding, loaders, case, seed, order, i >= 2)
                except Exception as exc:
                    exc.add_note(f'{name} seed={seed} order={order}')
                    raise
                row['warmups' if i < 2 else 'trials'].append(raw)
            ms = {m: median(t['latency_ns'][m] for t in row['trials']) / 1e6 for m in MODES}
            row.update(median_ms=ms, speedup_r2_over_r3=ms['r2']/ms['r3'])
            save()
            print(f"{name}: R2 {ms['r2']:.3f} ms  R3 {ms['r3']:.3f} ms  {ms['r2']/ms['r3']:.3f}x", flush=True)
        if manifest() != data['sha256']:
            raise RuntimeError('binary or harness changed during comparison')
    except BaseException as exc:
        data['error'] = [repr(exc), *getattr(exc, '__notes__', ())]
        save()
        raise
    data['complete'] = True
    save()
    partial.rename(out)  # Windows refuses to replace an existing destination.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--quick-bench', type=Path, metavar='NEW_JSON', help='9 standard + 4 directed')
    group.add_argument('--bench', type=Path, metavar='NEW_JSON', help='45 standard + 4 directed')
    args = parser.parse_args()
    out = args.quick_bench or args.bench
    if out and (not out.parent.is_dir() or any(Path(str(out)+s).exists() for s in ('','.partial','.partial.tmp'))):
        parser.error('specify a new JSON path in an existing directory')
    if len(BASE) != 45 or len(general.QUICK) != 9 or not general.QUICK <= {c[0] for c in BASE}:
        raise RuntimeError('base registry changed')
    hashes = manifest()
    if hashes[R2.relative_to(ROOT).as_posix()] != R2_HASH:
        parser.error('archive DLL is not the pinned R2')
    if hashes[R3.relative_to(ROOT).as_posix()] == R2_HASH:
        parser.error('1/native_batch.dll is still R2; build R3 before running')
    general.prepare(out is not None)
    import numpy as np
    import candidate
    hw = bench.hardware_metadata()
    threads = bench.openblas_thread_limit(np)
    if out and (hw['cpu_affinity'] != list(range(20)) or threads != 20):
        raise RuntimeError('cannot confirm CPU0-19 and OpenBLAS20; refusing to time')
    binding, loaders = libraries()
    original = binding._library
    checks = {}
    try:
        for mode in MODES:
            binding._library = loaders[mode]
            checks[mode] = dict(general=general.correctness(np, candidate.sdpa),
                                semantic=semantic_checks(np, candidate.sdpa))
            print(f'{mode}: general + {len(checks[mode]["semantic"])} independent semantic checks passed', flush=True)
        if out:
            data = dict(complete=False, quick=bool(args.quick_bench), seed=SEED, hardware=hw,
                        openblas_threads=threads, python=sys.version, numpy=np.__version__,
                        target='candidate.sdpa/native_batch', sha256=hashes, checks=checks, cases=[])
            benchmark(np, candidate.sdpa, binding, loaders, out, bool(args.quick_bench), data)
    finally:
        binding._library = original


if __name__ == '__main__':
    main()
