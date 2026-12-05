"""Test v09 rectangles and exact causal edges with no BLAS in either contraction."""

import argparse
import ctypes as C
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from unittest.mock import patch
import warnings

from bench_hotspots import TASK, bench, candidate, np, pin_cpu
import bench_causal_row_pruning as row_pruning
import bench_exact_causal as exact
import _sleef_exp
import _streaming_mask

V09_COMMIT = '831b883'
V09_SOURCE = '1/experiments/v09/qk64_w2.cpp'
CASES = row_pruning.CASES[:5]
FIELDS = ('tiles', 'positions', 'winograd_positions', 'diagonal_positions',
          'pack_ns', 'qk_ns', 'softmax_ns', 'pv_ns')


class Trace(C.Structure):
    _fields_ = [(name, C.c_uint64) for name in FIELDS]


def native_trial(source, kernel, winograd, records=None):
    ns = {}
    exec(compile(source, '<v09-exact-dispatch>', 'exec'), ns)
    original = ns['_online_sdpa']

    def online(q, k, v, mask, factor, is_causal, streamed=False):
        if not is_causal or q.shape[-1] != 64:
            if records is not None:
                raise AssertionError('trace needs the native causal D=64 path')
            return original(q, k, v, mask, factor, is_causal, streamed)
        total_start = perf_counter_ns() if records is not None else 0
        if streamed:
            # The existing native checker validates the original broadcast
            # shape, including all globally and locally omitted positions.
            _streaming_mask.check_skipped(mask)
        mask_ns = perf_counter_ns() - total_start if records is not None else 0
        if mask is None:
            mask_type = 0
        elif mask.dtype == np.bool_:
            mask_type = 1
        else:
            if mask.dtype not in (np.float32, np.float64) or not mask.flags.aligned or any(s % mask.itemsize for s in mask.strides):
                mask = np.ascontiguousarray(mask, dtype=np.float64)
            mask_type = 2 if mask.dtype == np.float32 else 3
        query, key = [np.ascontiguousarray(a) for a in candidate._scaled_qk(q, k, factor)]
        value = np.ascontiguousarray(v, dtype=np.float64)
        b, h, lq, _ = q.shape
        lk, dv = value.shape[-2:]
        output = np.empty((b, h, lq, dv), dtype=np.float32)
        qb, kb = ns['_online_block_sizes'](b, h, lq, lk, True)
        if mask_type:
            mr, mc = (s // mask.itemsize for s in mask.strides[-2:])
            mask_base, (mb, mh, _, _) = mask.ctypes.data, mask.strides
        else:
            mask_base = mb = mh = mr = mc = 0
        stats = Trace() if records is not None else None
        stats_ptr = C.byref(stats) if stats is not None else None
        prepare_ns = perf_counter_ns() - total_start - mask_ns if records is not None else 0
        for bi, hi in np.ndindex(b, h):
            status = kernel(query[bi, hi].ctypes.data, key[bi, hi].ctypes.data,
                            value[bi, hi].ctypes.data, output[bi, hi].ctypes.data,
                            mask_base + bi * mb + hi * mh, lq, lk, dv, qb, kb,
                            mask_type, mr, mc, winograd, stats_ptr)
            if status:
                raise MemoryError('native v09 causal kernel could not allocate its workspace')
        if records is not None:
            record = {name: int(getattr(stats, name)) for name in FIELDS}
            record.update(prepare_ns=prepare_ns, mask_validation_ns=mask_ns)
            assert record['positions'] == b * h * sum(min(i + 1, lk) for i in range(lq))
            records.append(record)
        return output

    ns['_online_sdpa'] = online
    return ns


def native_edges(source, kernel):
    def factory(src):
        ns = native_trial(src, kernel, True)
        fn = ns['_online_sdpa']

        def promote_features(q, k, v, *args, **kwargs):
            if q.shape[-1] != 64:
                # The dispatcher has already selected the original scale.
                pad = [(0, 0)] * 3 + [(0, 64 - q.shape[-1])]
                q, k = np.pad(q, pad), np.pad(k, pad)
            return fn(q, k, v, *args, **kwargs)

        ns['_online_sdpa'] = promote_features
        return ns

    with patch.object(exact, 'make_exact', factory):
        return exact.check_edges(source)


def run(source, kernel, report):
    warmups, repeats, seed = report['warmups'], report['repeats'], report['root_seed']
    row_trim = row_pruning.make_trial(source, True)['sdpa']
    native = {label: native_trial(source, kernel, enabled)['sdpa']
              for label, enabled in (('v09', True), ('native_classic', False))}
    comparators = (('retained', candidate.sdpa), ('row_trim', row_trim), ('native_classic', native['native_classic']))
    report['edge_checks'] = native_edges(source, kernel)
    for case, rng in zip(CASES, np.random.SeedSequence(seed).spawn(len(CASES))):
        seeds = [int(x) for x in rng.generate_state(warmups + repeats + 1)]
        _, shape, kind, causal, _ = case
        for label, fn in comparators:
            row = bench.run_case(np, case, {'baseline': (fn, {}), 'candidate': (native['v09'], {})},
                                 seeds[:-1], seeds[-1], warmups)
            row['comparator'] = label
            row['wins'] = sum(t['latency_ns']['candidate'] < t['latency_ns']['baseline'] for t in row['trials'])
            report['runs'].append(row)
            m = row['median_ns']
            print(f'{case[0]:26} {label:14} {m["baseline"]/1e6:7.3f} -> {m["candidate"]/1e6:7.3f} ms '
                  f'{row["speedup"]:.3f}x {row["wins"]}/{repeats}', flush=True)
        arrays = bench.generate_inputs(np, seeds[0], shape)
        mask = bench.generate_mask(np, *shape[2:4], kind, seeds[-1])
        diagnostic = {}
        # Stage clocks and assertions are outside the speedup measurements.
        for label, enabled in (('v09', True), ('native_classic', False)):
            records = []
            fn = native_trial(source, kernel, enabled, records)['sdpa']
            with patch.object(np, 'matmul', side_effect=AssertionError('native path used NumPy matmul')):
                for _ in range(5):
                    fn(*arrays, attn_mask=mask, is_causal=causal)
            diagnostic[label] = {'trials': records, 'median': {f: median(row[f] for row in records) for f in records[0]}}
        report['diagnostics'][case[0]] = diagnostic
        print(' ', diagnostic['v09']['median'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sleef-include', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('use a new output path')
    pin_cpu(2)
    hardware = bench.hardware_metadata()
    features = np._core._multiarray_umath.__cpu_features__
    if (hardware.get('cpu_affinity') != [2] or bench.openblas_thread_limit(np) != 1
            or not (features.get('AVX2') and features.get('FMA3'))
            or _sleef_exp._KERNEL is None or _streaming_mask._ADD is None or _streaming_mask._CHECK is None):
        raise RuntimeError('requires CPU 2, one OpenBLAS thread, AVX2/FMA and the retained DLLs')
    def revision(ref):
        return subprocess.check_output(['git', 'rev-parse', ref], cwd=TASK, text=True).strip()

    def git_file(ref, path):
        return subprocess.check_output(['git', 'show', f'{ref}:{path}'], cwd=TASK)

    baseline_ref, v09_ref = revision(row_pruning.REFERENCE), revision(V09_COMMIT)
    source = Path(candidate.__file__).read_text(encoding='utf-8')
    if source != git_file(baseline_ref, '1/candidate.py').decode().replace('\r\n', '\n'):
        raise RuntimeError('live candidate differs from reference')
    v09_bytes = git_file(v09_ref, V09_SOURCE)
    cpp = Path(__file__).with_name('v09_causal_exact.cpp')
    header = args.sleef_include.resolve() / 'sleefinline_avx2.h'
    files = [Path(f) for f in (__file__, cpp, row_pruning.__file__, exact.__file__, bench.__file__,
                               candidate.__file__, _sleef_exp.__file__, _streaming_mask.__file__)]
    files += [f.with_suffix('.dll') for f in files[-2:]]
    flags = ['-std=c++17', '-O3', '-mavx2', '-mfma', '-ffp-contract=off', '-shared']
    report = {'experiment': 'v09-no-blas-exact-causal', 'reference_commit': baseline_ref, 'v09_commit': v09_ref,
              'v09_source_sha256': sha256(v09_bytes).hexdigest(), 'sleef_header_sha256': sha256(header.read_bytes()).hexdigest(),
              'compiler': subprocess.check_output(['clang++', '--version'], text=True).splitlines()[0],
              'compiler_flags': flags, 'hardware': hardware, 'numpy': np.__version__, 'openblas_threads_for_reference': 1,
              'warmups': 2, 'repeats': 8, 'root_seed': 20261210,
              'sha256': {f.relative_to(TASK).as_posix(): sha256(f.read_bytes()).hexdigest() for f in files},
              'runs': [], 'diagnostics': {}}
    with TemporaryDirectory(prefix='v09-causal-exact-') as temp:
        folder = Path(temp)
        (folder / 'qk64_w2.cpp').write_bytes(v09_bytes)
        dll = folder / 'causal.dll'
        subprocess.run(['clang++', *flags, '-I', str(folder), '-I', str(header.parent), str(cpp), '-o', str(dll)], check=True)
        report['dll_sha256'] = sha256(dll.read_bytes()).hexdigest()
        with os.add_dll_directory(str(Path(shutil.which('clang++')).resolve().parent)):
            library = C.CDLL(str(dll))
        kernel = library.v09_exact_head
        kernel.argtypes = (C.c_void_p,) * 5 + (C.c_ssize_t,) * 8 + (C.c_int, C.POINTER(Trace))
        kernel.restype = C.c_int
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error', RuntimeWarning)
                run(source, kernel, report)
        finally:
            # Windows prevents the temporary directory from removing a loaded DLL.
            C.windll.kernel32.FreeLibrary.argtypes = (C.c_void_p,)
            C.windll.kernel32.FreeLibrary(library._handle)
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
