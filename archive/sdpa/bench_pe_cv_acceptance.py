"""Item 5 acceptance. Run through sdpa_pe20_bench_lock.py on Windows.

smoke checks both pool widths, native and fallback calls, and the small suite.
full covers all 40 core/stress cases and six hard cases with the installed DLL.
Only complete public sdpa calls are timed. Each case shares one resident input.
"""
from collections import Counter
from contextlib import ExitStack, nullcontext, contextmanager
import ctypes
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from time import perf_counter_ns

import bench_pe as pe
import bench_pe_100x as large
import bench_sdpa as bench

ROOT = Path(__file__).resolve().parent
CPU_MASK = (1 << 20) - 1
OLD, ONE, ALL = 'frozen_1p', 'cv_1p', 'cv_20'
KERNEL = 'qk12_pe_cv'
FILES = ('candidate.py', 'fused_avx2.dll', 'fused_tiles.dll', 'bench_pe.py',
         'bench_pe_100x.py', 'bench_sdpa.py', Path(__file__).name)
HARD = dict(zip(('periodic', 'decode', 'heads'), pe.CASES[:3], strict=True))


def manifest():
    return {name: pe.sha((ROOT / name).read_bytes()) for name in FILES}


def topology(module, cpus):
    lib = module._tile_library()
    buf = (ctypes.c_int * (4 * len(cpus)))()
    count = lib.pe_topology(buf, len(buf))
    rows = [dict(zip(('cpu', 'unit', 'lane', 'is_e'), buf[i:i+4])) for i in range(0, len(buf), 4)]
    if count != len(cpus) or sorted(r['cpu'] for r in rows) != cpus:
        raise RuntimeError(f'expected CPUs {cpus}, got {count} workers: {rows}')
    if next(r['is_e'] for r in rows if r['cpu'] == pe.CPU) != 0:
        raise RuntimeError('CPU2 must be a P core')
    return rows


@contextmanager
def modules(affinity, hashes):
    import _ctypes
    import atexit
    import candidate

    # Identical files at a separate path give CV1 its own pool. Both CV modes
    # resolve their DLL through the unmodified candidate.sdpa -> _tile_library.
    with tempfile.TemporaryDirectory(prefix='sdpa_accept_cv1_') as tmp, ExitStack() as stack:
        for name in ('candidate.py', 'fused_tiles.dll', 'fused_avx2.dll'):
            copied = Path(shutil.copyfile(ROOT / name, Path(tmp) / name))
            if pe.sha(copied.read_bytes()) != hashes[name]:
                raise RuntimeError(f'CV1 control copy changed: {name}')
        spec = importlib.util.spec_from_file_location('accept_cv1', Path(tmp) / 'candidate.py')
        one = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(one)
        with affinity.pinned_caller():
            single = topology(one, [pe.CPU])
        lib = one._tile_library()
        atexit.unregister(lib.pe_shutdown)
        stack.callback(_ctypes.FreeLibrary, lib._handle)
        stack.callback(lib.pe_shutdown)
        # A fallback during correctness may load the serial DLL from tmp too.
        def release_serial():
            if one._native_library.cache_info().currsize:
                _ctypes.FreeLibrary(one._native_library()._handle)
        stack.callback(release_serial)
        team = topology(candidate, list(range(20)))
        if candidate._tile_library()._handle == lib._handle:
            raise RuntimeError('CV1 and CV20 unexpectedly share a worker pool')
        yield {OLD: pe.frozen_module(), ONE: one, ALL: candidate}, {OLD: [pe.CPU], ONE: single, ALL: team}


def pin(affinity, mode):
    return nullcontext() if mode == ALL else affinity.pinned_caller()


def select(mode):
    os.environ['SDPA_KERNEL'] = 'qk12_repeat' if mode == OLD else KERNEL


def digest(np, array):
    if array.flags.c_contiguous:
        return pe.sha(array)
    # Hash logical values in C order for the suite's intentionally strided views.
    return pe.sha(np.ascontiguousarray(array))


def make_case(np, case, hard, hundred, seed):
    name, shape, kind, causal, zeros = case
    stride = 2 if name == 'stress_strided128' else 1
    if hundred:
        if hard == 'decode' and bench.available_memory() < 13 * 2**30:
            raise MemoryError('100x decode needs 13 GiB free for the frozen single-P implementation')
        arrays, mask = large.generate(np, seed, shape)
        empty = [0] if hard == 'periodic' else []
        ref = large.reference(np, arrays, mask, hard)
    else:
        arrays = bench.generate_inputs(np, seed, shape, zeros, stride)
        mask = bench.generate_mask(np, *shape[2:4], kind, seed) if kind != 'none' else None
        allowed = bench.allowed_positions(np, shape, mask, causal)
        empty = np.flatnonzero(~allowed.any(axis=1)).tolist()
        ref = bench.performance_reference(np, *arrays, mask, allowed)
    return arrays, mask, empty, ref


def latency(np, ns):
    p50, p95 = np.percentile(ns, [50, 95]) / 1e6
    return {'median_ms': float(p50), 'p95_ms': float(p95)}


def measure(np, implementations, affinity, case, *, hard, hundred, seed, repeats, warmups):
    name, shape, kind, causal, zeros = case
    modes = [OLD, ONE, ALL] if hard else [OLD, ALL]
    arrays, mask, empty, ref = make_case(np, case, hard, hundred, seed)
    inputs = tuple(arrays) + (() if mask is None else (mask,))
    hashes = [digest(np, a) for a in inputs]
    kwargs = dict(attn_mask=mask, is_causal=causal)
    routes, verified, errors, trials = {}, {}, {}, []
    for index, order in enumerate(pe.orders(modes, warmups, seed) + pe.orders(modes, repeats, seed + 1)):
        times = {}
        for mode in order:
            mod = implementations[mode]
            select(mode)
            route = Counter()
            with pin(affinity, mode), (pe.observe(mod, route) if index == 0 else nullcontext()):
                if index < warmups:
                    output = mod.sdpa(*arrays, **kwargs)
                else:
                    start = perf_counter_ns()
                    output = mod.sdpa(*arrays, **kwargs)
                    times[mode] = perf_counter_ns() - start
            if index == 0:
                routes[mode] = dict(route)
                if mode != OLD and route['_pe_dispatch:True'] + route['_pe_dispatch:False'] != 1:
                    raise RuntimeError(f'{mode}/{name}: unobserved CV dispatch: {route}')
                if hard:
                    required = ('_pe_dispatch:True' if mode != OLD else
                                '_compress_repeated_rows:True' if hard == 'periodic' else '_stream_head')
                    if not route[required]:
                        raise RuntimeError(f'{mode}/{name}: missing {required}: {route}')
            # Every output either matches the fully checked guard bitwise or is checked anew.
            out_hash = digest(np, output)
            if (output.shape != ref.shape or output.dtype != np.float32 or
                    out_hash != verified.get(mode)):
                bench.check_output(np, output, ref, empty)
                errors[mode] = max(errors.get(mode, 0.0), float(np.max(np.abs(output - ref))))
                verified[mode] = out_hash
            del output
        if times:
            trials.append(dict(order=order, ns=times))
    if hashes != [digest(np, a) for a in inputs]:
        raise AssertionError(f'{name}: input changed')
    ns = {m: np.array([t['ns'][m] for t in trials]) for m in modes}
    stats = {m: latency(np, ns[m]) for m in modes}
    ratios = {}
    for control in modes[:-1]:
        paired = ns[control] / ns[ALL]
        ratios[control] = dict(median_paired=float(np.median(paired)),
                               median_time_ratio=float(np.median(ns[control]) / np.median(ns[ALL])),
                               rounds_ge_10x=int(np.count_nonzero(paired >= 10)))
    return dict(name=name, shape=shape, hard_family=hard, score_pair_scale=100 if hundred else 1,
                mask=kind, causal=causal, qkv_zero_probability=zeros, seed=seed,
                input_strides=[a.strides for a in arrays], input_sha256=hashes, empty_rows=empty,
                reference_sha256=pe.sha(ref), last_verified_output_sha256=verified, max_abs_error=errors,
                routes=routes, trials=trials, latency=stats, speedup_vs_cv20=ratios,
                passes_frozen_10x=(ratios[OLD]['median_paired'] >= 10) if hard else None)


def inventory(smoke):
    for i, case in enumerate(bench.CASES + bench.STRESS_CASES):
        if not smoke or case[0] == 'shape_value32':
            yield case, None, False, 20261204 + i
    for hundred in (False, True):
        if hundred and smoke:
            break
        for i, (family, (_, name, shape, kind, causal)) in enumerate(HARD.items()):
            if hundred:
                name, shape = name + '_100x', large.SHAPES[family]
            yield (name, shape, kind, causal, 0), family, hundred, (9040 if hundred else 100) + i


def main():
    parser = bench.chinese_parser(description='20 核 P/E CV 三方验收，默认只在终端显示结果。')
    parser.add_argument('action', choices=('smoke', 'full'), help='短测（4 组）或全量验收（46 组）')
    parser.add_argument('--output', type=Path, metavar='文件', help='可选：另存 JSON 到新文件')
    args = parser.parse_args()
    partial = None
    if args.output is not None:
        partial = args.output.with_suffix(args.output.suffix + '.partial')
        if args.output.exists() or partial.exists() or not args.output.parent.is_dir():
            parser.error('请选择已有目录下的新输出文件')
    smoke = args.action == 'smoke'
    for var in bench.THREAD_VARS:
        os.environ[var] = '1'
    os.environ['PE_LAYOUT'] = 'interleaved'
    for var in ('PE_QUERY_PANEL', 'PE_MASK_PARALLEL', 'PE_TILE_SHAPE'):
        os.environ.pop(var, None)
    sys.dont_write_bytecode = True
    affinity = pe.Affinity()
    if affinity.masks()[0] & CPU_MASK != CPU_MASK or not affinity.process(-1, CPU_MASK) or affinity.masks()[0] != CPU_MASK:
        raise RuntimeError('CV 验收需要可用的 CPU 0–19')
    import numpy as np
    hashes = manifest()
    report = dict(action=args.action, complete=False, utc_start=datetime.now(timezone.utc).isoformat(),
                  sha256=hashes, frozen_source=pe.FROZEN, frozen_source_sha256=pe.OLD_SHA,
                  frozen_dll_sha256=pe.OLD_DLL_SHA, python=sys.version, numpy=np.__version__,
                  hardware=bench.hardware_metadata(), blas_threads=pe.blas_limit(np), layout='interleaved',
                  kernels={OLD: 'qk12_repeat', ONE: KERNEL, ALL: KERNEL},
                  warmups=1 if smoke else 2, suite_rounds=2 if smoke else 6, hard_rounds=2 if smoke else 24,
                  method='Resident seeded input per shape. Serial permutation blocks. Full-call perf_counter_ns. '
                         'First warmup profiled. All outputs checked against FP64 or identical verified output. '
                         'Linear P95 of per-call latencies. 10x gate uses median of paired frozen/CV20 ratios.',
                  cases=[])
    with modules(affinity, hashes) as (implementations, workers):
        report['workers'] = workers
        report['small_correctness'] = {}
        for mode, mod in implementations.items():
            select(mode)
            with pin(affinity, mode):
                count = bench.check_small_inputs(np, mod.sdpa)
            if count != 12:
                raise RuntimeError(f'expected 12 small checks, got {count}')
            report['small_correctness'][mode] = count
        print('正确性检查通过：冻结单 P、CV 单 P、CV 20 核各 12 项。加速比取逐轮配对倍率的中位数；— 表示该用例未测该对照。', flush=True)
        print('用例 | 冻结单 P 中位 (ms) | CV 单 P 中位 (ms) | CV 20 核中位 (ms) | CV 20 核 P95 (ms) | 相对冻结单 P 加速 | 相对 CV 单 P 加速', flush=True)
        for case, family, hundred, seed in inventory(smoke):
            row = measure(np, implementations, affinity, case, hard=family, hundred=hundred,
                          seed=seed, repeats=report['hard_rounds' if family else 'suite_rounds'],
                          warmups=report['warmups'])
            report['cases'].append(row)
            times, speedup = row['latency'], row['speedup_vs_cv20']
            medians = ' | '.join(f"{times[mode]['median_ms']:.3f}" if mode in times else '—' for mode in (OLD, ONE, ALL))
            ratios = ' | '.join(f"{speedup[mode]['median_paired']:.3f}×" if mode in speedup else '—' for mode in (OLD, ONE))
            print(f"{row['name']} | {medians} | {times[ALL]['p95_ms']:.3f} | {ratios}", flush=True)
            if partial is not None:
                partial.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf8')
    if hashes != manifest():
        raise RuntimeError('runner, input implementation or DLL changed during the run')
    if len(report['cases']) != (4 if smoke else 46):
        raise RuntimeError('incomplete case inventory')
    report.update(complete=True, utc_finished=datetime.now(timezone.utc).isoformat())
    if partial is not None:
        partial.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf8')
        partial.rename(args.output)
        print(f'结果已保存：{args.output}')


if __name__ == '__main__':
    main()
