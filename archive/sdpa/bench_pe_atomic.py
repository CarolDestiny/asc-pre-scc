"""Compare production CV, atomic and frozen CPU2 SDPA on one periodic causal square.

Run on idle Windows x64. The PE processes both get CPUs 0-19 before DLL load.
Only the synchronous production sdpa call is timed, including input validation.
"""

import argparse
from contextlib import ExitStack, contextmanager
import ctypes
from datetime import datetime, timezone
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import traceback
from unittest.mock import patch

import bench_pe as pe
import bench_sdpa as bench

ROOT = Path(__file__).resolve().parent
CV, ATOMIC, SERIAL = 'pe_cv', 'pe_atomic', 'repeat_cpu2'
MODES = (CV, ATOMIC, SERIAL)
CASE = ('primary', 'periodic_causal', (1, 1, 2048, 2048, 64, 64), 'boolean', True)
MASK = (1 << 20) - 1
PAIRS = 60
CV_HEADER = 'controls/pe_pool_cv.hpp'
CV_HEADER_SHA = '252d7c63b30675cd7289484632e329215136089419fa7b8aceb79ff0416f3c9b'
CV_DLL_SHA = '3bee61156e23d17bd6a1fdc2d46f6e4aa45b6f49e51732ece3d80b5c122443d3'


def restrict(affinity, mask):
    original, _ = affinity.masks()
    if original & mask != mask:
        raise RuntimeError(f'required CPUs {mask:#x} unavailable in process mask {original:#x}')
    if not affinity.process(-1, mask):
        raise ctypes.WinError(ctypes.get_last_error())
    if affinity.masks()[0] != mask:
        raise RuntimeError(f'failed to establish process affinity {mask:#x}')


def thread_ids():
    """Observe which OS threads pool initialization adds to this process."""
    from ctypes import wintypes as w

    class ThreadEntry(ctypes.Structure):
        _fields_ = [(name, w.DWORD) for name in ('size', 'usage', 'tid', 'pid')] + [
            ('priority', w.LONG), ('delta', w.LONG), ('flags', w.DWORD)]

    api = ctypes.WinDLL('kernel32', use_last_error=True)
    snapshot = api.CreateToolhelp32Snapshot
    snapshot.argtypes, snapshot.restype = [w.DWORD, w.DWORD], w.HANDLE
    for fn in (api.Thread32First, api.Thread32Next):
        fn.argtypes, fn.restype = [w.HANDLE, ctypes.POINTER(ThreadEntry)], w.BOOL
    api.CloseHandle.argtypes = [w.HANDLE]
    handle = snapshot(0x04, 0)  # TH32CS_SNAPTHREAD
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        entry = ThreadEntry(size=ctypes.sizeof(ThreadEntry))
        ok = api.Thread32First(handle, ctypes.byref(entry))
        ids = set()
        while ok:
            if entry.pid == os.getpid():
                ids.add(entry.tid)
            entry.size = ctypes.sizeof(entry)
            ok = api.Thread32Next(handle, ctypes.byref(entry))
        if ctypes.get_last_error() != 18:  # ERROR_NO_MORE_FILES
            raise ctypes.WinError(ctypes.get_last_error())
        return ids
    finally:
        api.CloseHandle(handle)


def unexpected_fallback(*args, **kwargs):
    raise RuntimeError('production sdpa left the required native kernel')


def load_pe(path, mode):
    import candidate

    # Let the real cached loader set the production ABI and shutdown hook for
    # this handle. The override is gone before topology, warmup and timing.
    dll = ctypes.CDLL(str(path))
    with patch.object(candidate.ctypes, 'CDLL', return_value=dll):
        if candidate._pe_library() is not dll:
            raise RuntimeError('PE library already initialized before selecting DLL')
    candidate._native_stream_head = candidate._stream_head = unexpected_fallback
    before = thread_ids()
    rows = pe.topology(candidate, pe.ALL, MASK)
    added = sorted(thread_ids() - before)
    if len(added) != (20 if mode == CV else 19):
        raise RuntimeError(f'{mode}: unexpected number of persistent pool threads {len(added)}')
    if ({r['cpu'] for r in rows} != set(range(20)) or
            sorted(r['is_e'] for r in rows) != [0] * 8 + [1] * 12):
        raise RuntimeError(f'{mode}: expected CPUs 0-19 with 8 P and 12 E cores, got {rows}')
    return candidate, rows, added


def worker(pipe, mode, path):
    try:
        affinity = pe.Affinity()
        mask = 1 << pe.CPU if mode == SERIAL else MASK
        restrict(affinity, mask)
        kernel = 'qk12_repeat' if mode == SERIAL else 'qk12_pe'
        os.environ['SDPA_KERNEL'] = kernel
        import numpy as np
        blas = pe.blas_limit(np)
        rows, added = None, []
        if mode == SERIAL:
            mod = pe.frozen_module()
            mod._native_head = mod._stream_head = unexpected_fallback
        else:
            mod, rows, added = load_pe(path, mode)
        pipe.send(('ok', dict(pid=os.getpid(), kernel=kernel, process_mask=mask,
                              blas_threads=blas, workers=rows, pool_thread_ids=added)))
        sample_mode = pe.OLD if mode == SERIAL else pe.ALL
        while (request := pipe.recv()) is not None:
            seed, phase = request
            pipe.send(('ok', pe.sample(np, mod, sample_mode, affinity, CASE, seed, phase)))
    except Exception:
        pipe.send(('error', traceback.format_exc()))
    finally:
        pipe.close()


@contextmanager
def client(mode, path):
    ctx = mp.get_context('spawn')
    pipe, child = ctx.Pipe()
    proc = ctx.Process(target=worker, args=(child, mode, path))
    proc.start()
    child.close()
    try:
        yield pipe, pe.receive(pipe)
    finally:
        try:
            if proc.is_alive():
                pipe.send(None)
        except OSError:
            pass
        pipe.close()
        proc.join(10)
        if proc.is_alive():
            proc.terminate()
            proc.join()
        proc.close()


def run_round(np, clients, order, seed, phase):
    arrays, mask = pe.inputs(np, CASE, seed)
    hashes = pe.fingerprints(arrays, mask)
    allowed = bench.allowed_positions(np, CASE[2], mask, True)
    empty = np.flatnonzero(~allowed.any(axis=1))
    reference = bench.performance_reference(np, *arrays, mask, allowed)
    runs, outputs = {}, {}
    for mode in order:
        pipe = clients[mode]
        pipe.send((seed, phase))
        output, run = pe.receive(pipe)  # completes before the next worker is asked to run
        if run.pop('inputs_sha256') != hashes:
            raise AssertionError(f'{mode}, seed {seed}: paired input mismatch')
        bench.check_output(np, output, reference, empty)
        run.update(output_sha256=pe.sha(output), max_abs_error=float(np.max(np.abs(output - reference))))
        if mode != SERIAL:
            outputs[mode] = output.view(np.uint32)
        runs[mode] = run
    if not np.array_equal(outputs[CV], outputs[ATOMIC]):
        raise AssertionError(f'seed {seed}: CV and atomic outputs differ bitwise')
    return dict(phase=phase, seed=seed, order=order, inputs_sha256=dict(zip(('q', 'k', 'v', 'mask'), hashes)),
                reference_sha256=pe.sha(reference), zero_rows=empty.tolist(), pe_bitwise_equal=True, runs=runs)


def summarize(np, rounds):
    def quantiles(values):
        levels = (25, 50, 75, 95)
        return dict(zip((f'p{p}' for p in levels), np.percentile(values, levels).tolist()))

    times = {m: np.array([r['runs'][m]['ns'] for r in rounds]) for m in MODES}
    latency = {m: quantiles(t / 1e6) for m, t in times.items()}
    speedups = []
    for a, b in ((CV, ATOMIC), (SERIAL, ATOMIC), (SERIAL, CV)):
        speedups.append(dict(numerator=a, denominator=b, ratios=quantiles(times[a] / times[b]),
                             denominator_wins=int(np.count_nonzero(times[b] < times[a]))))
    return dict(latency_ms=latency, paired_speedups=speedups)


def manifest(old, new):
    names = (Path(__file__).name, 'bench_pe.py', 'bench_sdpa.py', 'candidate.py', 'fused.cpp',
             'pe.cpp', 'pe_pool.hpp', CV_HEADER, 'pe_queries.inc', 'pe_keys_heads.inc', 'fused_avx2.dll')
    paths = {name: ROOT / name for name in names}
    paths.update(old_dll=old, new_dll=new)
    return {name: pe.sha(path.read_bytes()) for name, path in paths.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--old-dll', required=True, type=Path, help='frozen production condition-variable DLL')
    parser.add_argument('--new-dll', type=Path, default=ROOT / 'fused_pe.dll', help='production atomic DLL')
    parser.add_argument('--output', type=Path, required=True, help='new JSON file in an existing directory')
    parser.add_argument('--seed', type=int, default=100, help='first seed (default 100)')
    args = parser.parse_args()
    if os.name != 'nt' or args.seed < 0 or args.output.exists() or not args.output.parent.is_dir():
        parser.error('requires Windows, nonnegative seed and a new output path in an existing directory')
    old, new = args.old_dll.resolve(strict=True), args.new_dll.resolve(strict=True)
    hashes = manifest(old, new)
    if hashes['old_dll'] != CV_DLL_SHA or hashes[CV_HEADER] != CV_HEADER_SHA:
        parser.error('old DLL or control header differs from the frozen production CV control')
    if hashes['new_dll'] == hashes['old_dll']:
        parser.error('new DLL is identical to the CV control')

    restrict(pe.Affinity(), MASK)  # inherited by children; CPU2 worker narrows it before importing NumPy
    for var in bench.THREAD_VARS:
        os.environ[var] = '1'
    os.environ.pop('PE_LAYOUT', None)  # production interleaving for both DLLs
    import numpy as np
    report = dict(utc_start=datetime.now(timezone.utc).isoformat(), python=sys.version,
                  numpy=np.__version__, hardware=bench.hardware_metadata(), blas_threads=pe.blas_limit(np),
                  old_dll=str(old), new_dll=str(new), sha256=hashes, serial_source=pe.FROZEN,
                  serial_source_sha256=pe.OLD_SHA, shape=CASE[2], mask=CASE[1], pairs=PAIRS,
                  layout='production interleaved', timer='perf_counter_ns around production sdpa()', modes={})
    with ExitStack() as stack:
        clients = {}
        for mode, path in ((CV, old), (ATOMIC, new), (SERIAL, None)):
            clients[mode], report['modes'][mode] = stack.enter_context(client(mode, path))
        if report['modes'][CV]['workers'] != report['modes'][ATOMIC]['workers']:
            raise RuntimeError('ordered CPU/unit/lane/core-type maps differ; cannot compare slices')
        # The periodic mask and causal costs are fixed. Both production builds
        # use the same weighted cuts and layout with this ordered topology.
        report['warmup'] = run_round(np, clients, MODES, args.seed, 'guard')
        rounds = []
        for i, order in enumerate(pe.orders(MODES, PAIRS, args.seed), start=1):
            rounds.append(run_round(np, clients, order, args.seed + i, 'measure'))
        report['rounds'] = rounds
    if manifest(old, new) != hashes:
        raise RuntimeError('benchmark artifacts changed during measurement')
    report['summary'] = summarize(np, rounds)
    report['utc_finished'] = datetime.now(timezone.utc).isoformat()
    with args.output.open('x', encoding='utf8') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(report['summary'], indent=2))
    print(args.output)


if __name__ == '__main__':
    main()
