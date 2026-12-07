"""Short Windows P/E comparison of the retained SDPA and v0, one CPU at a time."""

import argparse
import ctypes as C
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import struct
import subprocess
import sys
from unittest.mock import patch
import warnings

from bench_hotspots import TASK, bench, candidate, np, pin_cpu
import _sleef_exp
import _streaming_mask

SQUARE = (1, 1, 2048, 2048, 64, 64)
CORE_CASES = {case[0]: case for case in bench.CASES}
CASES = (
    CORE_CASES['shape_short64'],
    CORE_CASES['mask_none'],
    ('square2048', SQUARE, 'none', False, 0),
    ('square2048_causal', SQUARE, 'none', True, 0),
    ('square2048_boolean_causal', SQUARE, 'boolean', True, 0),
    ('square2048_additive', SQUARE, 'additive', False, 0),
    CORE_CASES['large_rect_additive_causal'],
    ('shortq_longk128', (1, 1, 256, 8192, 128, 64), 'none', False, 0),
)


def topology(kernel):
    query = kernel.GetLogicalProcessorInformationEx
    query.argtypes = (C.c_int, C.c_void_p, C.POINTER(C.c_uint32))
    size = C.c_uint32()
    if query(0, None, C.byref(size)) or C.get_last_error() != 122:
        raise C.WinError(C.get_last_error())
    data = C.create_string_buffer(size.value)
    if not query(0, data, C.byref(size)):
        raise C.WinError(C.get_last_error())
    cores, offset = [], 0
    while offset < size.value:
        relation, length, flags, efficiency = struct.unpack_from('<IIBB', data, offset)
        groups = struct.unpack_from('<H', data, offset + 30)[0]
        if relation != 0 or length != 32 + 16 * groups or groups != 1:
            raise RuntimeError('unsupported Windows CPU topology')
        mask, group = struct.unpack_from('<QH', data, offset + 32)
        if group != 0:
            raise RuntimeError('benchmark requires Windows processor group 0')
        cores.append({'efficiency_class': efficiency, 'smt': bool(flags & 1),
                      'logical_cpus': [i for i in range(64) if mask & (1 << i)]})
        offset += length
    return cores


def pin_checked(kernel, cpu):
    pin_cpu(cpu)
    mask, system = C.c_size_t(), C.c_size_t()
    if not kernel.GetProcessAffinityMask(kernel.GetCurrentProcess(), C.byref(mask), C.byref(system)):
        raise C.WinError(C.get_last_error())
    if mask.value != 1 << cpu or kernel.GetCurrentProcessorNumber() != cpu or bench.openblas_thread_limit(np) != 1:
        raise RuntimeError(f'expected only CPU {cpu} and one OpenBLAS thread')


def native_probe():
    # Count the actual native calls outside the timed region, including the
    # additive checker for globally or locally omitted causal columns.
    case = CORE_CASES['large_rect_additive_causal']
    _, shape, kind, causal, _ = case
    arrays = bench.generate_inputs(np, 472, shape)
    mask = bench.generate_mask(np, *shape[2:4], kind, 51)
    allowed = bench.allowed_positions(np, shape, mask, causal)
    reference = bench.performance_reference(np, *arrays, mask, allowed)

    def check_result(value):
        bench.check_output(np, value, reference, np.flatnonzero(~allowed.any(axis=-1)))

    with (patch.object(_sleef_exp, '_KERNEL', wraps=_sleef_exp._KERNEL) as exp,
          patch.object(_streaming_mask, '_ADD', wraps=_streaming_mask._ADD) as add,
          patch.object(_streaming_mask, '_CHECK', wraps=_streaming_mask._CHECK) as check):
        check_result(candidate.sdpa(*arrays, attn_mask=mask, is_causal=causal))
        counts = dict(sleef_exp=exp.call_count, mask_add=add.call_count, mask_check=check.call_count)
        if not all(counts.values()):
            raise AssertionError(f'expected the native paths to execute: {counts}')
        for invalid in (np.nan, np.inf, -10001.0):
            rejected = mask.copy()
            rejected[0, -1] = invalid  # The entire last column is causally omitted.
            try:
                candidate.sdpa(*arrays, attn_mask=rejected, is_causal=True)
            except ValueError:
                continue
            raise AssertionError('candidate accepted an invalid omitted mask entry')
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--p-cpu', type=int, default=2)
    parser.add_argument('--e-cpu', type=int, default=8)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('choose a new output file')
    kernel = C.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = C.c_void_p
    kernel.GetProcessAffinityMask.argtypes = (C.c_void_p, C.POINTER(C.c_size_t), C.POINTER(C.c_size_t))
    cores = topology(kernel)
    classes = {cpu: core['efficiency_class'] for core in cores for cpu in core['logical_cpus']}
    cpu = {'P': args.p_cpu, 'E': args.e_cpu}
    if len(set(classes.values())) != 2 or any(value not in classes for value in cpu.values()) or classes[cpu['P']] <= classes[cpu['E']]:
        parser.error('choose available CPUs of the requested P and E types')

    implementations = {'baseline': bench.load_implementation('baseline:sdpa'),
                       'candidate': bench.load_implementation('candidate:sdpa')}
    revisions = {'baseline': '3ceeee2', 'candidate': 'ac1b499'}
    for key, ref in revisions.items():
        file = f'{key}.py'
        expected = subprocess.check_output(['git', 'show', f'{ref}:1/{file}'], cwd=TASK)
        if expected.replace(b'\r\n', b'\n') != (TASK / file).read_bytes().replace(b'\r\n', b'\n'):
            raise RuntimeError(f'{file} differs from {ref}')
    if any(fn is None for fn in (_sleef_exp._KERNEL, _streaming_mask._ADD, _streaming_mask._CHECK)):
        raise RuntimeError('both retained native DLLs must be loaded')
    features = np._core._multiarray_umath.__cpu_features__
    if not (features.get('AVX2') and features.get('FMA3')):
        raise RuntimeError('requires AVX2 and FMA3')

    root_seed, warmups, repeats = 20261212, 2, 4
    report = dict(experiment='single-core-type-paired-sdpa', utc_started=datetime.now(timezone.utc).isoformat(),
                  head=bench.command('git', 'rev-parse', 'HEAD'), revisions=revisions,
                  hardware=bench.hardware_metadata(), selected_cpu=cpu, topology=cores,
                  openblas_threads=1, python=sys.version, numpy=np.__version__,
                  blas={k: v for k, v in np.show_config(mode='dicts').get('Build Dependencies', {}).get('blas', {}).items()
                        if 'directory' not in k},
                  blocks_per_case_per_core=2, warmups_per_block=warmups, repeats_per_block=repeats,
                  root_seed=root_seed, correctness={}, cases=[])
    files = (Path(__file__), Path(bench.__file__), Path(candidate.__file__), TASK / 'baseline.py',
             Path(_sleef_exp.__file__), Path(_streaming_mask.__file__), TASK / '_sleef_exp.dll',
             TASK / '_streaming_mask.dll', Path(__file__).with_name('bench_hotspots.py'))
    report['sha256'] = {p.resolve().relative_to(TASK).as_posix(): sha256(p.read_bytes()).hexdigest() for p in files}
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        for core in ('E', 'P'):
            pin_checked(kernel, cpu[core])
            checks = {name: bench.check_small_inputs(np, fn) for name, (fn, _) in implementations.items()}
            report['correctness'][core] = dict(scalar_cases=checks, native_calls=native_probe(), invalid_omitted_masks=3)
            print(f'{core} CPU {cpu[core]}: {report["correctness"][core]}', flush=True)
        for index, (case, rng) in enumerate(zip(CASES, np.random.SeedSequence(root_seed).spawn(len(CASES)))):
            seeds = [int(x) for x in rng.generate_state(2 * (warmups + repeats) + 1)]
            mask_seed = seeds[-1]
            runs = {'P': [], 'E': []}
            order = ('E', 'P') if index % 2 == 0 else ('P', 'E')
            for block, core_order in enumerate((order, order[::-1])):
                start = block * (warmups + repeats)
                for core in core_order:
                    pin_checked(kernel, cpu[core])
                    if bench.memory_estimate(case) > min(1 << 30, (bench.available_memory() or 0) // 2):
                        raise RuntimeError(f'{case[0]} exceeds the short-test memory budget')
                    result = bench.run_case(np, case, implementations, seeds[start:start + warmups + repeats], mask_seed, warmups)
                    runs[core].append(result)
            medians = {core: {name: median(t['latency_ns'][name] for r in results for t in r['trials'])
                              for name in implementations} for core, results in runs.items()}
            speedup = {core: m['baseline'] / m['candidate'] for core, m in medians.items()}
            slowdown = {name: medians['E'][name] / medians['P'][name] for name in implementations}
            record = dict(case=case[0], core_order=[order, order[::-1]], runs=runs, median_ns=medians,
                          speedup=speedup, e_over_p_latency=slowdown)
            report['cases'].append(record)
            print(f'{case[0]:29} E {medians["E"]["baseline"]/1e6:7.3f} -> {medians["E"]["candidate"]/1e6:7.3f} ms '
                  f'({speedup["E"]:.3f}x) P {speedup["P"]:.3f}x | E/P latency '
                  f'v0 {slowdown["baseline"]:.3f}x candidate {slowdown["candidate"]:.3f}x', flush=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
