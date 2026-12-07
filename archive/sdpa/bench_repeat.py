"""Paired, full-call benchmark of repeated-row mask compression on Windows."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import statistics
import time

import bench_sdpa as bench


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('choose a new output path')
    api = ctypes.windll.kernel32
    api.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    if not api.SetProcessAffinityMask(-1, 4):
        raise ctypes.WinError()
    for name in bench.THREAD_VARS:
        os.environ[name] = '1'
    import numpy as np
    import candidate

    modes = ('qk12_shared_round', 'qk12_repeat')
    root = Path(__file__).resolve().parent
    warmups, repeats, first_seed = 4, 60, 100
    report = dict(cpu=2, warmups=warmups, repeats=repeats, first_measured_seed=first_seed + warmups, cases=[],
                  sha256={n: hashlib.sha256((root/n).read_bytes()).hexdigest()
                          for n in ('candidate.py', 'fused.cpp', 'fused_avx2.dll')})
    for length, kind, causal in [(2048, 'boolean', True), (2048, 'boolean', False),
                                (2048, 'random', True), (2048, 'none', False), (256, 'boolean', True)]:
        shape = (1, 1, length, length, 64, 64)
        mask = bench.generate_mask(np, length, length, kind, 42)
        allowed = bench.allowed_positions(np, shape, mask, causal)
        empty = np.flatnonzero(~allowed.any(axis=1))
        timings = {name: [] for name in modes}
        max_diff = 0.0
        different_values = 0
        saved_mask = None if mask is None else mask.copy()
        for i in range(warmups + repeats):
            arrays = bench.generate_inputs(np, first_seed + i, shape)
            saved = tuple(a.copy() for a in arrays)
            outputs = {}
            for name in modes[::1 if i%2 == 0 else -1]:
                os.environ['SDPA_KERNEL'] = name
                start = time.perf_counter_ns()
                outputs[name] = candidate.sdpa(*arrays, attn_mask=mask, is_causal=causal)
                elapsed = (time.perf_counter_ns()-start)/1e6
                if i >= warmups:
                    timings[name].append(elapsed)
                for actual, original in zip(arrays, saved):
                    np.testing.assert_array_equal(actual, original)
                if mask is not None:
                    np.testing.assert_array_equal(mask, saved_mask)
            expected = bench.performance_reference(np, *saved, saved_mask, allowed)
            for output in outputs.values():
                bench.check_output(np, output, expected, empty)
            a, b = (outputs[n] for n in modes)
            max_diff = max(max_diff, float(np.max(np.abs(a.astype('d')-b))))
            different_values += int(np.count_nonzero(a.view('u4') != b.view('u4')))
        before, after = (np.asarray(timings[n]) for n in modes)
        speedups = before/after
        medians = {n: statistics.median(t) for n,t in timings.items()}
        case = dict(shape=shape, mask=kind, causal=causal, median_ms=medians,
                    paired_speedup_quartiles=np.percentile(speedups,[25,50,75]).tolist(),
                    wins=int((speedups>1).sum()), max_abs_vs_baseline=max_diff,
                    different_fp32_values=different_values, times_ms=timings)
        report['cases'].append(case)
        print(length, kind, causal, medians, case['paired_speedup_quartiles'], case['wins'], max_diff, flush=True)
    with args.output.open('x', encoding='utf8') as f:
        json.dump(report, f, indent=2)
        f.write('\n')


if __name__ == '__main__':
    main()
