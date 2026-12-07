"""Repeat the 2048 causal + Boolean native SDPA kernel on a selected Windows CPU."""
import argparse
import ctypes
import os
import statistics
import time

import _paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu', type=int, default=2)
    parser.add_argument('--repeats', type=int, default=400)
    args = parser.parse_args()
    if not 0 <= args.cpu < 64 or args.repeats < 1:
        parser.error('expected cpu 0..63 and positive repeats')
    api = ctypes.windll.kernel32
    api.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    if not api.SetProcessAffinityMask(-1, 1 << args.cpu):
        raise ctypes.WinError()
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    import numpy as np
    import bench_sdpa as bench
    import candidate

    shape = (1, 1, 2048, 2048, 64, 64)
    q, k, v = bench.generate_inputs(np, 102, shape)
    mask = bench.generate_mask(np, 2048, 2048, 'boolean', 42)
    allowed = bench.allowed_positions(np, shape, mask, True)
    expected = bench.performance_reference(np, q, k, v, mask, allowed)
    query = q[0, 0].astype(np.float64)
    keys = candidate._pack_native_keys(k)
    out = np.empty_like(q)
    run = candidate._native_head()
    call = (query.ctypes.data, keys.ctypes.data, v.ctypes.data, mask.ctypes.data,
            *mask.strides, 2048, 2048, 0.125, True, candidate._NATIVE_MODES['direct16_skip'], out.ctypes.data)
    run(*call)
    bench.check_output(np, out, expected, np.flatnonzero(~allowed.any(axis=1)))
    times = []
    for _ in range(args.repeats):
        start = time.perf_counter_ns()
        run(*call)
        times.append(time.perf_counter_ns() - start)
    bench.check_output(np, out, expected, np.flatnonzero(~allowed.any(axis=1)))
    print(f'CPU {api.GetCurrentProcessorNumber()}, calls {len(times)}, native median {statistics.median(times)/1e6:.3f} ms')


if __name__ == '__main__':
    main()
