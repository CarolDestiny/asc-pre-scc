"""Public native_batch correctness gate; opt in to paired whole-call timing with
--bench NEW.json or --quick-bench NEW.json. Requires the built kernels in 1/.
No build, implementation patching, or timing in the default invocation.
"""
import argparse
import ctypes
import hashlib
from itertools import permutations
import json
import os
from pathlib import Path
import random
from statistics import median
import sys
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / '1'
sys.path.insert(0, str(SRC))
import bench_sdpa as bench  # stdlib only; configure threads before NumPy loads

MODES = ('v00', 'qk12_pe_cv', 'native_batch')
SEED = 20261207
SPECIAL = (
    ('wide_d', (1, 1, 8192, 8192, 8192, 16), 'none', False, 0),
    ('decode', (1, 1, 1, 65536, 64, 64), 'none', False, 0),
    ('heads_4x8', (8, 32, 4, 8, 64, 64), 'none', False, 0),
    ('periodic_causal', (1, 1, 2048, 2048, 64, 64), 'boolean', True, 0),
    ('heldout_odd', (3, 5, 73, 137, 67, 39), 'additive', True, 0),
)
QUICK = {'mask_none', 'mask_additive_causal', 'stress_rect_short_key', 'stress_width128',
         'stress_strided128', 'decode', 'heads_4x8', 'periodic_causal', 'heldout_odd'}
LAYOUTS = ('dense', 'negative', 'transpose', 'step', 'zero-bh', 'zero-feature')


def view(np, rng, shape, layout):
    def draw(s):
        return rng.uniform(-10, 10, s).astype('f4')
    b, h, n, d = shape
    if layout == 'negative':
        return draw(shape)[::-1, ::-1, ::-1, ::-1]
    if layout == 'transpose':
        return draw((h, b, d, n)).transpose(1, 0, 3, 2)
    if layout == 'step':
        return draw((b, h, n, 2*d))[..., 1::2]
    if layout == 'zero-bh':
        return np.broadcast_to(draw((1, 1, n, d)), shape)
    if layout == 'zero-feature':
        return np.broadcast_to(draw((b, h, n, 1)), shape)
    return draw(shape)


def small(np, fn, seed, shape, layouts, mask_type, mask_form, causal, scale):
    rng = np.random.default_rng(seed)
    b, h, q, k, d, dv = shape
    arrays = tuple(view(np, rng, (b, h, length, width), layout)
                   for (length, width), layout in zip(((q, d), (k, d), (k, dv)), layouts))
    mask = None
    if mask_type:
        dims = {'scalar': (), 'key': (k,), 'row': (q, 1), 'head': (1, h, q, k),
                'batch': (b, 1, q, k), 'full': (b, h, q, k)}[mask_form]
        if dims:
            # Build transposed storage and reverse the last axis *after* casting.
            mask = rng.integers(-2, 4, dims[::-1]).T
            if mask_type == 'bool':
                mask = mask > 0
            else:
                mask = np.where(mask > -2, mask / 3, -np.inf).astype(mask_type)
            mask = mask[..., ::-1]
            if mask.ndim >= 2:
                mask[..., 0, :] = False if mask_type == 'bool' else -np.inf
        else:
            mask = np.array(False if mask_type == 'bool' else -np.inf, dtype=mask_type)
    opts = dict(attn_mask=mask, is_causal=causal, scale=scale)
    inputs = arrays if mask is None else (*arrays, mask)
    saved = [a.copy() for a in inputs]
    ref = bench.small_reference(np, *arrays, **opts)
    got = fn(*arrays, **opts)
    bench.check_output(np, got, ref, ())
    # Only genuinely empty rows must be bit-exact zero; accidental cancellation
    # of nonempty values need not be exact. Preserve the batch and head axes.
    if mask is not None:
        allowed = np.broadcast_to(mask if mask.dtype == np.bool_ else np.isfinite(mask), (b, h, q, k))
        if causal:
            allowed = allowed & (np.arange(k) <= np.arange(q)[:, None])
        if np.any(got[~allowed.any(axis=-1)] != 0):
            raise AssertionError('fully masked row is not exactly zero')
    for a, copy in zip(inputs, saved):
        np.testing.assert_array_equal(a, copy, err_msg='modified input')


def invalid(np, fn):
    def rejects(label, arrays, **kwargs):
        try:
            fn(*arrays, is_causal=True, **kwargs)
        except ValueError:
            return
        raise AssertionError(f'accepted invalid {label}')

    shape = (2, 3, 3, 13, 7, 5)
    arrays = bench.generate_inputs(np, SEED, shape)
    for name, a in zip('qkv', arrays):
        old = a.flat[-1]
        for bad in (np.nan, np.inf, -np.inf):
            a.flat[-1] = bad  # last head; for K/V, beyond the causal prefix
            rejects(f'{name} tail {bad}', arrays, attn_mask=np.array(False))
        a.flat[-1] = old
    for dtype in ('f2', 'f4', 'f8'):
        mask = np.zeros((2, 1, 3, 13), dtype)[..., ::-1]
        for bad in (np.nan, np.inf, 10016, -10016):
            mask[-1, 0, -1, -1] = bad
            rejects(f'{dtype} mask tail {bad}', arrays, attn_mask=mask)
    for bad in (-10.01, 10.01, np.inf, -np.inf, np.nan):
        rejects(f'scale {bad}', arrays, scale=bad)


def correctness(np, fn):
    base = bench.check_small_inputs(np, fn)
    if base != 12:
        raise RuntimeError(f'unexpected base suite size: {base}')
    # Deterministic coverage, independent of the random sample. Include tile
    # boundaries, unequal D/Dv, decode, many small heads and both rectangles.
    shapes = ((2, 3, 5, 9, 7, 11), (1, 2, 1, 257, 3, 17), (3, 5, 9, 1, 17, 1),
              (1, 1, 8, 32, 64, 64), (2, 1, 17, 33, 15, 9), (1, 2, 3, 31, 65, 33))
    kinds = ('bool', 'f2', 'f4', 'f8')
    forms = ('head', 'batch', 'full', 'key', 'row', 'scalar')
    scales = (None, -10., 0., 10., -0.75, 0.125)
    cases = [(shape, tuple(LAYOUTS[(i+j) % 6] for j in range(3)), kind, forms[i],
              (i+ki) % 2 == 0, scales[i]) for i, shape in enumerate(shapes)
             for ki, kind in enumerate(kinds)]
    r = random.Random(SEED)
    for _ in range(64):
        shape = (r.randint(1, 3), r.randint(1, 3), r.randint(1, 12), r.randint(1, 19),
                 r.choice((1, 3, 8, 13, 32, 63, 64, 65)), r.choice((1, 5, 16, 31, 64)))
        cases.append((shape, r.choices(LAYOUTS, k=3), r.choice((None, *kinds)), r.choice(forms),
                      bool(r.getrandbits(1)), r.choice(scales)))
    for i, case in enumerate(cases):
        try:
            small(np, fn, SEED+i, *case)
        except Exception as exc:
            exc.add_note(f'seed={SEED+i}, case={case}')
            raise
    invalid(np, fn)
    return dict(base=base, directed=24, random=64, invalid=26, seed=SEED)


def batch_probe(np, fn):
    """One *warmed*, untimed public call, deliberately ineligible for old CV.
    Count actual project DLL calls, not environment labels or Python wrappers.
    """
    arrays = bench.generate_inputs(np, SEED, (2, 3, 5, 9, 7, 11))
    mask = np.ones((1, 3, 5, 9), np.float16)
    opts = dict(attn_mask=mask, is_causal=True)
    fn(*arrays, **opts)
    calls = []

    def observe(code, offset, callee, first_arg):
        if isinstance(callee, ctypes._CFuncPtr):
            for owner in (callee._objects or {}).values():
                if isinstance(owner, ctypes.CDLL) and owner._name and Path(owner._name).resolve().is_relative_to(SRC):
                    calls.append(f'{Path(owner._name).name}:{getattr(callee, "__name__", "?")}')
                    break

    mon = sys.monitoring  # repo Python >= 3.12
    tool = 3
    mon.use_tool_id(tool, 'native_batch check')
    try:
        mon.register_callback(tool, mon.events.CALL, observe)
        mon.set_events(tool, mon.events.CALL)
        got = fn(*arrays, **opts)
    finally:
        mon.set_events(tool, 0)
        mon.register_callback(tool, mon.events.CALL, None)
        mon.free_tool_id(tool)
    bench.check_output(np, got, bench.small_reference(np, *arrays, **opts), ())
    if len(calls) != 1:
        raise AssertionError(f'expected one whole-batch DLL call on general input, saw {calls}')
    return calls[0]


def prepare(timed):
    if os.name == 'nt':
        if not ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.c_size_t((1<<20)-1)):
            raise ctypes.WinError()
    elif timed:
        raise RuntimeError('timing requires the Windows/OpenBLAS workstation')
    for var in bench.THREAD_VARS:
        os.environ[var] = '20' if timed else '1'
    for var in list(os.environ):
        if var.startswith('PE_'):
            del os.environ[var]
    os.environ['SDPA_KERNEL'] = 'native_batch'


def digest(np, a):
    if a.flags.c_contiguous:
        return hashlib.sha256(a).hexdigest()
    h = hashlib.sha256()
    for chunk in np.nditer(a, flags=['buffered', 'external_loop'], order='C', buffersize=65536):
        h.update(chunk.tobytes())
    return h.hexdigest()


def trial(np, case, seed, order, implementations):
    name, shape, kind, causal, zero = case
    stride = 2 if name == 'stress_strided128' else 1
    estimate = bench.memory_estimate(case, stride=stride)
    free = bench.available_memory()
    if free is None or estimate > min(free * .75, free - (2 << 30)):
        raise MemoryError(f'{name}: estimated {estimate} bytes, available {free}; abort, do not skip')
    arrays = bench.generate_inputs(np, seed, shape, zero, stride)
    mask = bench.generate_mask(np, *shape[2:4], kind, seed)
    opts = dict(attn_mask=mask, is_causal=causal)
    inputs = arrays if mask is None else (*arrays, mask)
    initial = [digest(np, a) for a in inputs]
    allowed = bench.allowed_positions(np, shape, mask, causal)
    empty = np.flatnonzero(~allowed.any(axis=1))
    ref = bench.performance_reference(np, *arrays, mask, allowed)
    del allowed
    times, errors = {}, {}
    for mode in order:
        os.environ['SDPA_KERNEL'] = mode
        fn = implementations[mode]
        start = perf_counter_ns()
        result = fn(*arrays, **opts)
        times[mode] = perf_counter_ns() - start
        bench.check_output(np, result, ref, empty)
        errors[mode] = float(np.max(np.abs(result-ref)))
        del result
        if initial != [digest(np, a) for a in inputs]:
            raise AssertionError(f'{mode} mutated input')
    return dict(seed=seed, order=order, ns=times, max_abs=errors, input_sha256=initial,
                available_bytes=free, estimated_bytes=estimate)


def manifest():
    files = [Path(__file__).resolve(), *SRC.glob('*.py'), *SRC.rglob('*.dll')]
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def benchmark(np, out, quick, implementations, checks, hw):
    cases = (*bench.CASES, *bench.STRESS_CASES, *SPECIAL)
    if len(cases) != 45 or not QUICK <= {c[0] for c in cases}:
        raise RuntimeError('benchmark case registry changed')
    partial = out.with_name(out.name + '.partial')
    if out.exists():
        raise FileExistsError(out)
    data = dict(complete=False, quick=quick, hardware=hw, openblas_threads=20,
                python=sys.version, numpy=np.__version__, checks=checks, sha256=manifest(), cases=[])
    # Exclusive creation prevents accidentally truncating a previous experiment.
    with partial.open('x', encoding='utf8') as f:
        json.dump(data, f)

    def checkpoint():
        tmp = partial.with_name(partial.name + '.tmp')
        with tmp.open('x', encoding='utf8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        tmp.replace(partial)

    try:
        for ix, case in enumerate(cases):
            name, shape, kind, causal, zero = case
            if quick and name not in QUICK:
                continue
            row = dict(name=name, shape=shape, mask=kind, causal=causal, zero_fraction=zero,
                       stride=2 if name=='stress_strided128' else 1, warmups=[], trials=[])
            data['cases'].append(row)
            orders = list(permutations(MODES))
            random.Random(SEED+ix).shuffle(orders)
            for i, order in enumerate([MODES, MODES[::-1], *orders]):
                seed = SEED + 100*ix + i
                try:
                    raw = trial(np, case, seed, order, implementations)
                except Exception as exc:
                    exc.add_note(f'{name}, seed={seed}, order={order}')
                    raise
                row['warmups' if i < 2 else 'trials'].append(raw)
                checkpoint()
            ms = {m: median(t['ns'][m] for t in row['trials']) / 1e6 for m in MODES}
            row['median_ms'] = ms
            row['native_speedup_vs'] = {m: ms[m]/ms['native_batch'] for m in MODES[:2]}
            print(name, ms, flush=True)
        if manifest() != data['sha256']:
            raise RuntimeError('implementation files changed during run')
    except BaseException as exc:
        data['error'] = repr(exc)
        checkpoint()
        raise
    data['complete'] = True
    checkpoint()
    partial.rename(out)  # Windows: refuses to replace an existing destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--bench', type=Path, metavar='OUTPUT', help='40 general + 5 held-out/special cases')
    group.add_argument('--quick-bench', type=Path, metavar='OUTPUT', help='9 representative cases, same protocol')
    args = parser.parse_args()
    out = args.bench or args.quick_bench
    if out and (not out.parent.is_dir() or out.exists() or out.with_name(out.name+'.partial').exists()):
        parser.error('specify a new output file in an existing directory (no prior .partial)')
    prepare(out is not None)
    import numpy as np
    import candidate
    import baseline
    if out:
        hw = bench.hardware_metadata()
        if hw['cpu_affinity'] != list(range(20)) or bench.openblas_thread_limit(np) != 20:
            raise RuntimeError('cannot confirm CPU0-19 and OpenBLAS20; refusing to time')
    try:
        entry = batch_probe(np, candidate.sdpa)
    except ValueError as exc:
        if 'unknown SDPA_KERNEL' in str(exc):
            raise SystemExit('native_batch is not implemented in 1/candidate.py; nothing timed') from exc
        raise
    checks = dict(native_batch=correctness(np, candidate.sdpa), batch_dll_entry=entry)
    print('native_batch checks passed:', checks, flush=True)
    if out:
        implementations = dict(zip(MODES, (baseline.sdpa, candidate.sdpa, candidate.sdpa)))
        for mode in MODES[:2]:
            os.environ['SDPA_KERNEL'] = mode
            checks[mode] = dict(base=bench.check_small_inputs(np, implementations[mode]))
        benchmark(np, out, bool(args.quick_bench), implementations, checks, hw)


if __name__ == '__main__':
    main()
