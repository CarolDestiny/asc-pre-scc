"""Compare production 2D Q x K tiles and Q-split on the same Windows CV pool.

Only candidate.sdpa() is timed. Native phase diagnostics replay selected measured
seeds after all production measurements, with a separate output buffer.
"""

import argparse
from collections import Counter
from contextlib import ExitStack
import ctypes as C
import json
import math
import os
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import bench_pe as pe
import bench_sdpa as bench
from bench_pe_atomic import CASE, MASK, restrict, thread_ids, unexpected_fallback

TILES, QUERIES, SERIAL = 'qk12_pe_tiles', 'qk12_pe', 'qk12_repeat'
PHASES = ('plan', 'dispatch', 'merge')
PHASE_TO_NS = {'ns': 1, 'us': 1000, 'ms': 1_000_000, 's': 1_000_000_000}


def configure_queries(dll):
    # Bind the original production Q-split ABI on the CV handle. Loading
    # candidate._pe_library() here would also load the unrelated atomic DLL.
    p, i, s = C.c_void_p, C.c_int, C.c_ssize_t
    dll.pe_validate.argtypes = [p, C.c_int64, p, p, C.c_int64]
    dll.pe_queries.argtypes = [p, p, p, p, s, s, i, i, C.c_double, i, p]
    dll.pe_validate.restype = dll.pe_queries.restype = i


def guard_native(stack, dll, counts):
    # Interpose only during warmup. The real export still runs and its real
    # return code is propagated. Timed calls use the unwrapped ctypes exports.
    def observe(name):
        native = getattr(dll, name)

        def checked(*args):
            if name == 'pe_tile_square' and args[-1]:
                raise RuntimeError('production tile call enabled native phase instrumentation')
            rc = native(*args)
            if rc <= 0:
                raise RuntimeError(f'{name} rejected the warmup ({rc})')
            counts[name] += 1
            return rc

        stack.enter_context(patch.object(dll, name, checked))

    for name in ('pe_validate', 'pe_queries', 'pe_tile_square'):
        observe(name)
    stack.enter_context(patch.object(dll, 'pe_keys_heads', unexpected_fallback))


def production(mode, module, dll, affinity, arrays, mask, measure, guard):
    os.environ['SDPA_KERNEL'] = mode
    counts = Counter()
    with ExitStack() as stack:
        if mode == SERIAL:
            stack.enter_context(affinity.pinned_caller())
            if guard:
                stack.enter_context(pe.observe(module, counts))
        else:
            # A rejected tile must never enter the Q-split control (or vice versa).
            other = '_pe_dispatch' if mode == TILES else '_tile_dispatch'
            stack.enter_context(patch.object(module, other, unexpected_fallback))
            if guard:
                guard_native(stack, dll, counts)
        start = perf_counter_ns() if measure else None
        out = module.sdpa(*arrays, attn_mask=mask, is_causal=True)
        ns = perf_counter_ns() - start if measure else None
    if guard:
        required = {SERIAL: ('_compress_repeated_rows:True',), QUERIES: ('pe_validate', 'pe_queries'),
                    TILES: ('pe_tile_square',)}[mode]
        if any(counts[name] != 1 for name in required):
            raise RuntimeError(f'{mode} did not use its native path exactly once: {dict(counts)}')
        if mode == TILES and counts['pe_queries'] or mode == QUERIES and counts['pe_tile_square']:
            raise RuntimeError(f'{mode} used the other native kernel: {dict(counts)}')
    return out, ns, dict(counts)


def test_input(np, seed):
    arrays, mask = pe.inputs(np, CASE, seed)
    allowed = bench.allowed_positions(np, CASE[2], mask, True)
    empty = np.flatnonzero(~allowed.any(axis=1))
    if empty.tolist() != [0]:
        raise AssertionError(f'unexpected fully masked rows: {empty}')
    ref = bench.performance_reference(np, *arrays, mask, allowed)
    return arrays, mask, pe.fingerprints(arrays, mask), ref, empty


def verify(np, out, ref, empty, arrays, mask, hashes):
    if pe.fingerprints(arrays, mask) != hashes:
        raise AssertionError('input bytes changed during the call')
    bench.check_output(np, out, ref, empty)
    delta = np.abs(out - ref)
    return dict(output_sha256=pe.sha(out), max_abs_error=float(delta.max()),
                max_fraction_of_tolerance=float((delta / (1e-4 + 1e-3 * np.abs(ref))).max()))


def run_round(np, modules, dll, affinity, seed, order, measure, guard=False):
    arrays, mask, hashes, ref, empty = test_input(np, seed)
    runs = {}
    for mode in order:
        out, ns, hits = production(mode, modules[mode], dll, affinity, arrays, mask, measure, guard)
        runs[mode] = verify(np, out, ref, empty, arrays, mask, hashes)
        if measure:
            runs[mode]['ns'] = ns
        if guard:
            runs[mode]['native_hits'] = hits
    return dict(seed=seed, order=order, inputs_sha256=hashes, empty_rows=empty.tolist(), runs=runs)


def merge_payload(np, mask, width, output):
    # Each query visits one partial Row per causal key column. The first pass
    # reads all maxima; the second reads all sums and 64 doubles per nonempty
    # partial. Count distinct fields once, excluding padding, metadata and cache
    # effects. The final tensor is written once, including fully masked rows.
    n = mask.shape[0]
    partials = sum(n - first for first in range(0, n, width))
    nonempty = 0
    for first in range(0, n, width):
        end = min(first + width, n)
        diagonal = np.tril(mask[first:end, first:end])
        nonempty += int(diagonal.any(axis=1).sum() + mask[end:, first:end].any(axis=1).sum())
    read = 8 * (2 * partials + output.shape[-1] * nonempty)
    return dict(partial_rows=partials, nonempty_partial_rows=nonempty, partial_field_bytes=read,
                output_bytes=output.nbytes, estimated_payload_bytes=read + output.nbytes)


def diagnose(np, dll, trial, unit, tile_width):
    arrays, mask, hashes, ref, empty = test_input(np, trial['seed'])
    if hashes != trial['inputs_sha256']:
        raise AssertionError('diagnostic replay differs from measured inputs')
    q, k, v = arrays
    out = np.full_like(q, np.nan)
    phases = (C.c_double * 3)(math.nan, math.nan, math.nan)
    rc = dll.pe_tile_square(q.ctypes.data, k.ctypes.data, v.ctypes.data, mask.ctypes.data,
                            mask.strides[-2], q.shape[-2], 1 / math.sqrt(q.shape[-1]),
                            out.ctypes.data, phases)
    if rc <= 0 or any(not math.isfinite(t) or t < 0 for t in phases) or sum(phases) <= 0:
        raise RuntimeError(f'invalid pe_tile_square diagnostic: rc={rc}, phases={list(phases)}')
    result = verify(np, out, ref, empty, arrays, mask, hashes)
    return dict(seed=trial['seed'], inputs_sha256=hashes, **result,
                matches_production_bits=result['output_sha256'] == trial['runs'][TILES]['output_sha256'],
                phase_ns={name: t * PHASE_TO_NS[unit] for name, t in zip(PHASES, phases)},
                merge_fraction_of_native_phases=phases[2] / sum(phases),
                merge_payload=merge_payload(np, mask, tile_width, out))


def percentiles(np, values):
    levels = (25, 50, 75, 95, 99)
    return dict(zip((f'p{p}' for p in levels), np.percentile(values, levels).tolist()))


def summarize(np, modes, rounds, diagnostics):
    times = {m: np.array([r['runs'][m]['ns'] for r in rounds]) for m in modes}
    summary = dict(latency_ns={m: percentiles(np, t) for m, t in times.items()},
                   paired_speedups=[], max_abs_error={}, max_fraction_of_tolerance={})
    for m in modes:
        for metric in ('max_abs_error', 'max_fraction_of_tolerance'):
            summary[metric][m] = max(r['runs'][m][metric] for r in rounds)
    for base, target in [(QUERIES, TILES)] + ([(SERIAL, QUERIES), (SERIAL, TILES)] if SERIAL in modes else []):
        summary['paired_speedups'].append(dict(numerator=base, denominator=target,
            ratio=percentiles(np, times[base] / times[target]), wins=int((times[target] < times[base]).sum())))
    if diagnostics:
        summary['diagnostic_phase_ns'] = {p: percentiles(np, [r['phase_ns'][p] for r in diagnostics]) for p in PHASES}
        summary['merge_fraction_of_native_phases'] = percentiles(np, [r['merge_fraction_of_native_phases'] for r in diagnostics])
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path, help='new JSON file in an existing directory')
    parser.add_argument('--pairs', type=int, default=36, help='at least 36, in complete blocks of permutations')
    parser.add_argument('--warmups', type=int, default=3, help='untimed rounds per mode (default 3)')
    parser.add_argument('--seed', type=int, default=100)
    parser.add_argument('--serial', action='store_true', help='include frozen qk12_repeat on P-core CPU2')
    parser.add_argument('--diagnostic-every', type=int, default=6, help='replay every Nth paired input after timing (0 disables)')
    parser.add_argument('--phase-unit', choices=PHASE_TO_NS, default='ms', help='unit returned in the native double[3] (default ms)')
    args = parser.parse_args()
    tile_shape = os.environ.get('PE_TILE_SHAPE', '256x256')
    if tile_shape not in ('128x128', '256x256', '512x256'):
        parser.error('PE_TILE_SHAPE must be 128x128, 256x256 or 512x256')
    tile_width = int(tile_shape.split('x')[1])
    modes = (TILES, QUERIES, SERIAL) if args.serial else (TILES, QUERIES)
    block = math.factorial(len(modes))
    if args.pairs < 36 or args.pairs % block:
        parser.error(f'--pairs must be >=36 and divisible by {block} for balanced order')
    if args.warmups < 1 or args.seed < 0 or args.diagnostic_every < 0:
        parser.error('requires a warmup, a nonnegative seed and a nonnegative diagnostic interval')
    if os.name != 'nt' or args.output.exists() or not args.output.parent.is_dir():
        parser.error('requires Windows and a new output file in an existing directory')

    affinity = pe.Affinity()
    restrict(affinity, MASK)
    for var in bench.THREAD_VARS:
        os.environ[var] = '1'
    os.environ['PE_LAYOUT'] = 'interleaved'
    import numpy as np
    import candidate

    blas_threads = pe.blas_limit(np)
    modules = {TILES: candidate, QUERIES: candidate}
    if args.serial:
        modules[SERIAL] = pe.frozen_module()
    before = thread_ids()
    dll = candidate._tile_library()
    path = Path(dll._name).resolve(strict=True)
    if path != (pe.ROOT / 'fused_tiles.dll').resolve():
        raise RuntimeError(f'expected the production CV fused_tiles.dll, got {path}')
    configure_queries(dll)
    artifacts = [path, Path(candidate.__file__)]
    if args.serial:
        artifacts.append(pe.ROOT / 'fused_avx2.dll')
    hashes = {p.name: pe.sha(p.read_bytes()) for p in artifacts}
    with ExitStack() as stack:
        stack.enter_context(patch.object(candidate, '_pe_library', candidate._tile_library))
        rows = pe.topology(candidate, pe.ALL, MASK)
        added = thread_ids() - before
        if len(added) != 20 or sorted(r['is_e'] for r in rows) != [0] * 8 + [1] * 12:
            raise RuntimeError(f'expected the 20-thread CV pool on 8P+12E, got {len(added)} threads and {rows}')
        for name in ('_stream_head', '_native_stream_head'):
            stack.enter_context(patch.object(candidate, name, unexpected_fallback))
        if args.serial:
            for name in ('_stream_head', '_native_head'):
                stack.enter_context(patch.object(modules[SERIAL], name, unexpected_fallback))
        warmups = [run_round(np, modules, dll, affinity, args.seed + 2*i, order, False, guard=i == 0)
                   for i, order in enumerate(pe.orders(modes, args.warmups, args.seed))]
        rounds = [run_round(np, modules, dll, affinity, args.seed + 2*i + 1, order, True)
                  for i, order in enumerate(pe.orders(modes, args.pairs, args.seed + 1))]
        diagnostics = [diagnose(np, dll, trial, args.phase_unit, tile_width)
                       for trial in rounds[::args.diagnostic_every]] if args.diagnostic_every else []
    if affinity.masks()[0] != MASK or any(pe.sha(p.read_bytes()) != hashes[p.name] for p in artifacts):
        raise RuntimeError('affinity or benchmark artifacts changed during the run')
    summary = summarize(np, modes, rounds, diagnostics)
    report = dict(shape=CASE[2], mask='periodic boolean plus causal', modes=modes, pairs=args.pairs,
                  seed=args.seed, timer='perf_counter_ns around synchronous production sdpa',
                  atol=1e-4, rtol=1e-3, dll=str(path), sha256=hashes, process_mask=MASK,
                  pool_thread_ids=sorted(added), workers=rows, layout='interleaved', blas_threads=blas_threads,
                  serial_source=pe.FROZEN if args.serial else None, serial_cpu=pe.CPU if args.serial else None,
                  diagnostic_every=args.diagnostic_every, native_phase_unit=args.phase_unit,
                  PE_TILE_SHAPE=tile_shape,
                  phase_costs=dict(plan='tile list, cost prefix and worker cuts',
                                   dispatch='CV submit through completion of validation, packing and tile compute',
                                   merge='caller combines partial rows and stores normalized output'),
                  diagnostic_bytes_note='Distinct FP64 partial fields read plus final FP32 output written. Excludes metadata, padding and cache traffic.',
                  warmups=warmups, rounds=rounds, diagnostics=diagnostics, summary=summary)
    with args.output.open('x', encoding='utf8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
