"""Paired Windows full-call SDPA benchmark. Run on an otherwise idle machine.

Example: python -B bench_pe.py --output results/pe-full.json
All three modes use persistent, serially driven processes. Only sdpa() is timed;
worker startup, RNG, verification, profiling, affinity changes and IPC are not.
"""

import argparse
from collections import Counter
from contextlib import contextmanager, ExitStack, nullcontext
import ctypes as C
from datetime import datetime, timezone
import hashlib
from itertools import permutations
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter_ns
import traceback
import types

import bench_sdpa as bench  # stdlib only: set BLAS limits before importing NumPy

ROOT = Path(__file__).resolve().parent
FROZEN = '63413a5bb7da802f566eaf6222cf6e4cabfecdb2:1/candidate.py'
# 63413a5:1/results/qk12-repeat-full-1t.json (DLL is intentionally untracked).
OLD_SHA = 'd0623e066311ef23ae108a740f25e80577d3dd821d70d833ebee7b261669bbc7'
OLD_DLL_SHA = '9cc9422c0928f1c076287842a19cb415a06e833ecc6af66f26549431538c7d89'
CPU = 2
OLD, ALL, ONE = 'old_1p', 'pe_all', 'pe_1p'
CASES = (
    ('primary', 'periodic_causal', (1, 1, 2048, 2048, 64, 64), 'boolean', True),
    ('primary', 'decode', (1, 1, 1, 65536, 64, 64), 'none', False),
    ('primary', 'heads_4x8', (8, 32, 4, 8, 64, 64), 'none', False),
    ('secondary', 'rectangle', (1, 1, 512, 8192, 64, 64), 'none', False),
    ('secondary', 'decode_causal', (1, 1, 1, 65536, 64, 64), 'none', True),
    ('secondary', 'heads_16x16', (8, 32, 16, 16, 64, 64), 'none', False),
)
FILES = ('bench_pe.py', 'bench_sdpa.py', 'candidate.py', 'fused.cpp', 'pe.cpp',
         'pe_pool.hpp', 'pe_queries.inc', 'pe_keys_heads.inc', 'fused_avx2.dll', 'fused_pe.dll')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def inputs(np, case, seed):
    _, _, shape, kind, _ = case
    arrays = bench.generate_inputs(np, seed, shape)
    mask = bench.generate_mask(np, *shape[2:4], kind, seed) if kind != 'none' else None
    return arrays, mask


def fingerprints(arrays, mask):
    return [sha(a) for a in (*arrays, mask) if a is not None]


class Affinity:
    def __init__(self):
        api = C.WinDLL('kernel32', use_last_error=True)
        ptr, size = C.c_void_p, C.c_size_t
        self.get = api.GetProcessAffinityMask
        self.get.argtypes, self.get.restype = [ptr, C.POINTER(size), C.POINTER(size)], C.c_int
        self.process = api.SetProcessAffinityMask
        self.process.argtypes, self.process.restype = [ptr, size], C.c_int
        self.thread = api.SetThreadAffinityMask
        self.thread.argtypes, self.thread.restype = [ptr, size], size

    def masks(self):
        proc, system = C.c_size_t(), C.c_size_t()
        if not self.get(-1, C.byref(proc), C.byref(system)):
            raise C.WinError(C.get_last_error())
        return proc.value, system.value

    @contextmanager
    def pinned_caller(self):
        previous = self.thread(-2, 1 << CPU)  # GetCurrentThread() pseudo handle
        if not previous:
            raise C.WinError(C.get_last_error())
        try:
            yield
        finally:
            if not self.thread(-2, previous):
                raise C.WinError(C.get_last_error())


def topology(module, mode, mask):
    fn = module._pe_library().pe_topology
    fn.argtypes, fn.restype = [C.POINTER(C.c_int), C.c_int], C.c_int
    # Capacity is in ints, not bytes; allocate four ints per possible worker.
    count = mask.bit_count()
    data = (C.c_int * (4 * count))()
    n = fn(data, len(data))
    if not 0 < n <= count:
        raise RuntimeError(f'{mode}: invalid worker count {n} for mask {mask:#x}')
    rows = [dict(zip(('cpu', 'unit', 'lane', 'is_e'), data[4*i:4*i+4])) for i in range(n)]
    cpus = [r['cpu'] for r in rows]
    if (len(set(cpus)) != n or any(c < 0 or not mask & (1 << c) for c in cpus)
            or not any(r['cpu'] == CPU and r['is_e'] == 0 for r in rows)
            or (mode == ONE and cpus != [CPU]) or (mode == ALL and n != 20)):
        raise RuntimeError(f'{mode}: unexpected worker topology {rows}')
    return rows


def frozen_module():
    source = subprocess.check_output(['git', 'show', FROZEN], cwd=ROOT)
    if sha(source) != OLD_SHA or sha((ROOT / 'fused_avx2.dll').read_bytes()) != OLD_DLL_SHA:
        raise RuntimeError('old production source/DLL differs from qk12-repeat-full-1t.json')
    mod = types.ModuleType('frozen_candidate')
    mod.__file__ = str(ROOT / 'candidate.py')  # locates the verified serial DLL
    exec(compile(source, FROZEN, 'exec'), mod.__dict__)
    return mod


@contextmanager
def observe(module, route):
    def profile(frame, event, result):
        if event != 'return' or frame.f_globals is not module.__dict__:
            return
        name = frame.f_code.co_name
        if name in ('_pe_dispatch', '_compress_repeated_rows'):
            route[f'{name}:{result}'] += 1
        elif name in ('_native_stream_head', '_stream_head'):
            route[name] += 1

    prior = sys.getprofile()
    sys.setprofile(profile)
    try:
        yield
    finally:
        sys.setprofile(prior)


def sample(np, mod, mode, affinity, case, seed, phase):
    arrays, mask = inputs(np, case, seed)
    before = fingerprints(arrays, mask)
    route = Counter()
    guard = phase == 'guard'
    with (affinity.pinned_caller() if mode == OLD else nullcontext()), \
         (observe(mod, route) if guard else nullcontext()):
        start = perf_counter_ns() if phase == 'measure' else None
        output = mod.sdpa(*arrays, attn_mask=mask, is_causal=case[-1])
        elapsed = perf_counter_ns() - start if start is not None else None
    if before != fingerprints(arrays, mask):
        raise AssertionError(f'{mode} mutated input on {case[1]}, seed {seed}')
    if guard:
        if mode == OLD:
            # Native compressed for the periodic square, serial native for the
            # rectangle. Tiny heads and single queries used production NumPy.
            expected = {'periodic_causal': '_compress_repeated_rows:True',
                        'rectangle': '_native_stream_head'}.get(case[1], '_stream_head')
        else:
            expected = '_pe_dispatch:True'
        if not route[expected]:
            raise AssertionError(f'{mode}/{case[1]}: expected {expected}, observed {dict(route)}')
    return output, dict(ns=elapsed, inputs_sha256=before, route=dict(route) if guard else None)


def blas_limit(np):
    count = bench.openblas_thread_limit(np)
    if count != 1:
        raise RuntimeError(f'expected verifiable single-thread OpenBLAS, got {count}')
    return count


def worker(pipe, mode):
    try:
        affinity = Affinity()
        original, system = affinity.masks()
        if not original & (1 << CPU):
            raise RuntimeError('benchmark affinity must include baseline CPU2')
        if mode == ONE and not affinity.process(-1, 1 << CPU):
            raise C.WinError(C.get_last_error())
        process, _ = affinity.masks()
        if process != (1 << CPU if mode == ONE else original):
            raise RuntimeError(f'{mode}: unexpected process affinity {process:#x}')
        os.environ['SDPA_KERNEL'] = 'qk12_repeat' if mode == OLD else 'qk12_pe'
        import numpy as np
        import candidate
        mod = frozen_module() if mode == OLD else candidate
        workers = None if mode == OLD else topology(mod, mode, process)
        pipe.send(('ok', dict(pid=os.getpid(), process_mask=process, system_mask=system,
                              workers=workers, kernel=os.environ['SDPA_KERNEL'],
                              caller_cpu=CPU if mode == OLD else None, blas_threads=blas_limit(np))))
        while (request := pipe.recv()) is not None:
            pipe.send(('ok', sample(np, mod, mode, affinity, *request)))
    except Exception:
        pipe.send(('error', traceback.format_exc()))
    finally:
        pipe.close()


def receive(pipe):
    status, payload = pipe.recv()
    if status != 'ok':
        raise RuntimeError(payload)
    return payload


@contextmanager
def client(mode):
    ctx = mp.get_context('spawn')
    pipe, child = ctx.Pipe()
    process = ctx.Process(target=worker, args=(child, mode))
    process.start()
    child.close()
    try:
        yield pipe, receive(pipe)
    finally:
        try:
            if process.is_alive():
                pipe.send(None)
        except (BrokenPipeError, OSError):
            pass
        pipe.close()
        process.join(10)
        if process.is_alive():
            process.terminate()
            process.join()
        process.close()


def orders(modes, n, seed):
    # Each complete shuffled block uses each permutation once. Position and
    # relative-order balance are exact for the default 12 triples (or pairs).
    block = list(permutations(modes))
    rng = random.Random(seed)
    result = []
    while len(result) < n:
        rng.shuffle(block)
        result.extend(block)
    return result[:n]


def comparison(np, rounds, baseline, other):
    a, b = [np.array([r['runs'][m]['ns'] for r in rounds]) for m in (baseline, other)]
    ratios = a / b
    return dict(numerator=baseline, denominator=other,
                paired_speedup_p25_p50_p75=np.percentile(ratios, [25, 50, 75]).tolist(),
                median_time_ratio=float(np.median(a)/np.median(b)), wins=int((a > b).sum()))


def run_case(np, clients, case, case_index, args):
    tier, name, shape, kind, causal = case
    modes = list(clients)
    # Disjoint deterministic RNG streams, independent of case selection and warmup count.
    base = args.seed + case_index * (1 << 40)
    phases = [('guard' if i == 0 else 'warmup', base + 2*i, order) for i, order in
              enumerate(orders(modes, args.warmups, base))]
    phases += [('measure', base + 2*i + 1, order) for i, order in
               enumerate(orders(modes, args.pairs, base + 1))]
    phases.append(('replay', base, tuple(modes)))
    rounds, measured, first = [], [], {}
    for phase, seed, order in phases:
        arrays, mask = inputs(np, case, seed)
        hashes = fingerprints(arrays, mask)
        # For a causal rectangular case keys beyond the last query are invisible.
        # The independent reference uses at most an 8 MiB FP64 score tile per head.
        keys = min(shape[2:4]) if causal else shape[3]
        refshape = (*shape[:3], keys, *shape[4:])
        m = mask[:, :keys] if mask is not None else None
        allowed = bench.allowed_positions(np, refshape, m, causal)
        empty = np.flatnonzero(~allowed.any(axis=1))
        q, k, v = arrays
        expected = bench.performance_reference(np, q, k[:, :, :keys], v[:, :, :keys], m, allowed)
        del arrays, q, k, v, allowed, mask, m
        runs = {}
        for mode in order:
            pipe = clients[mode]
            pipe.send((case, seed, phase))
            output, run = receive(pipe)  # never time concurrently with another process
            if run.pop('inputs_sha256') != hashes:
                raise AssertionError(f'nonidentical paired input: {mode}/{name}/{seed}')
            bench.check_output(np, output, expected, empty)
            run.update(max_abs_error=float(np.max(np.abs(output - expected))), output_sha256=sha(output))
            if phase == 'guard':
                first[mode] = run['output_sha256']
            if phase == 'replay' and run['output_sha256'] != first[mode]:
                raise AssertionError(f'{mode}/{name}: identical seed gave different output')
            runs[mode] = run
        entry = dict(phase=phase, seed=seed, order=order, runs=runs, inputs_sha256=hashes,
                     reference_sha256=sha(expected), zero_rows=empty.tolist())
        rounds.append(entry)
        if phase == 'measure':
            measured.append(entry)
    speedups = [comparison(np, measured, mode, ALL) for mode in (OLD, ONE) if mode in clients]
    print(name, [(s['numerator'], s['paired_speedup_p25_p50_p75']) for s in speedups], flush=True)
    return dict(tier=tier, name=name, shape=shape, mask=kind, causal=causal, rounds=rounds,
                speedups=speedups, median_ms={m: float(np.median([r['runs'][m]['ns'] for r in measured])/1e6)
                                               for m in modes})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pairs', type=int, default=12)
    parser.add_argument('--warmups', type=int, default=3)
    parser.add_argument('--seed', type=int, default=100)
    parser.add_argument('--cases', choices=['primary', 'secondary', 'all'], default='all')
    parser.add_argument('--same-path', action=argparse.BooleanOptionalAction, default=True,
                        help='also time qk12_pe in a separate process restricted to CPU2 (default)')
    args = parser.parse_args()
    if os.name != 'nt' or args.pairs < 12 or args.warmups < 1 or args.seed < 0:
        parser.error('requires Windows, >=12 pairs, >=1 warmup and a nonnegative seed')
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error('supply a new output path in an existing directory')
    for var in bench.THREAD_VARS:
        os.environ[var] = '1'
    import numpy as np
    modes = [OLD, ALL] + ([ONE] if args.same_path else [])
    manifest = {f: sha((ROOT/f).read_bytes()) for f in FILES}
    report = dict(utc_start=datetime.now(timezone.utc).isoformat(), python=sys.version, numpy=np.__version__,
                  hardware=bench.hardware_metadata(), thread_env={v: os.environ[v] for v in bench.THREAD_VARS},
                  PE_LAYOUT=os.getenv('PE_LAYOUT'), blas_threads=blas_limit(np), sha256=manifest,
                  old_git_source=FROZEN, old_python_sha256=OLD_SHA, warmups=args.warmups, pairs=args.pairs,
                  seed=args.seed, verification='per call: identical input bytes before/after, independent FP64 '
                  'reference (atol=1e-4, rtol=1e-3), exact empty rows; bitwise replay of first seed',
                  modes={}, cases=[])
    with ExitStack() as stack:
        clients = {}
        for mode in modes:
            clients[mode], report['modes'][mode] = stack.enter_context(client(mode))
        for index, case in enumerate(CASES):
            if args.cases in ('all', case[0]):
                report['cases'].append(run_case(np, clients, case, index, args))
    if any(sha((ROOT/f).read_bytes()) != digest for f, digest in manifest.items()):
        raise RuntimeError('benchmark artifacts changed during run; discard results')
    report['utc_finished'] = datetime.now(timezone.utc).isoformat()
    with args.output.open('x', encoding='utf8') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
