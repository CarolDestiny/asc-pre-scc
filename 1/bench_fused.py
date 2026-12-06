"""Compare fused kernels with the NumPy streaming path, on identical inputs."""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import bench_sdpa as bench


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('choose a new output path')
    for variable in bench.THREAD_VARS:
        os.environ[variable] = '1'
    import numpy as np
    import candidate

    modes = ('numpy', *candidate._NATIVE_MODES)
    repeats = len(modes)  # Each mode occupies every timing position once.
    root = Path(__file__).resolve().parent
    report = dict(numpy=np.__version__, python=platform.python_version(),
                  cpu=platform.processor(), blas_threads=bench.openblas_thread_limit(np),
                  warmups=2, repeats=repeats, cases=[], sha256={
                      name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                      for name in ('candidate.py', 'fused.cpp', 'fused_avx2.dll')})
    for length, kind, causal in [(256, 'boolean', True), (2048, 'boolean', True),
                                (2048, 'none', False), (2048, 'block', True), (2048, 'key_groups', True)]:
        shape = (1, 1, length, length, 64, 64)
        if kind == 'key_groups':
            # One visible group per nonempty 32-key tile, independent of causality.
            mask = np.arange(length)[None, :] // 4 % 8 == np.arange(length)[:, None] // 8 % 8
        else:
            mask = bench.generate_mask(np, length, length, kind, 42)
        allowed = bench.allowed_positions(np, shape, mask, causal)
        empty = np.flatnonzero(~allowed.any(axis=1))
        trials = {mode: [] for mode in modes}
        saved_mask = None if mask is None else mask.copy()
        for index in range(2 + repeats):
            arrays = bench.generate_inputs(np, 100 + index, shape)
            saved = [array.copy() for array in arrays]
            expected = bench.performance_reference(np, *arrays, mask, allowed)
            for mode in modes[index % len(modes):] + modes[:index % len(modes)]:
                os.environ['SDPA_KERNEL'] = mode
                start = perf_counter_ns()
                out = candidate.sdpa(*arrays, attn_mask=mask, is_causal=causal)
                elapsed = perf_counter_ns() - start
                bench.check_output(np, out, expected, empty)
                for actual, original in zip(arrays, saved):
                    np.testing.assert_array_equal(actual, original)
                if mask is not None:
                    np.testing.assert_array_equal(mask, saved_mask)
                if index >= 2:
                    trials[mode].append(elapsed)
        medians = {key: median(values) / 1e6 for key, values in trials.items()}
        print(length, kind, causal, medians, flush=True)
        report['cases'].append(dict(shape=shape, mask=kind, causal=causal, median_ms=medians,
                                    measured_seeds=list(range(102, 102 + repeats)), latency_ns=trials))
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main()
