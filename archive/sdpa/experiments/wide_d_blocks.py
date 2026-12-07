"""Full-call paired block experiment on the workstation's CPU0-19 (Windows).
Run with the repo venv; pass a new .json filename to preserve the raw timings.
"""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
from time import perf_counter_ns

SRC = Path(__file__).resolve().parents[3] / '1'
sys.path.insert(0, str(SRC))
import bench_sdpa as bench

MODES = {'v00': None, '128x256': (128, 256), '512x1024': (512, 1024), '128x8192': (128, 8192)}
SHAPE = (1, 1, 8192, 8192, 8192, 16)


def run():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument('--query-sweep', action='store_true', help='vary query rows with 1024 keys per tile')
    suite.add_argument('--policy-check', action='store_true', help='compare production selection to v00 and legacy tiles')
    args_cli = parser.parse_args()
    blocks = MODES
    orders = [(0,1,2,3), (0,1,3,2), (1,2,0,3), (2,3,1,0), (3,0,2,1)]
    if args_cli.query_sweep:
        blocks = {'v00': None, **{f'{q}x1024': (q, 1024) for q in (512, 1024, 2048, 4096, 8192)}}
        # A Williams design balances positions and previous modes across six measured rounds.
        base = (0, 1, 5, 2, 4, 3)
        orders = [tuple(range(6))] + [tuple((j + i) % 6 for j in base) for i in range(6)]
    if args_cli.policy_check:
        blocks = {'v00': None, 'legacy': (128, 256), 'auto': None}
        orders = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (2, 1, 0)]
    out = args_cli.output
    if out.exists():
        raise FileExistsError(out)
    api = ctypes.windll.kernel32
    mask = (1 << 20) - 1
    p = ctypes.c_void_p(-1)
    if not api.SetProcessAffinityMask(p, ctypes.c_size_t(mask)):
        raise ctypes.WinError()
    for key in bench.THREAD_VARS:
        os.environ[key] = '20'
    os.environ['SDPA_KERNEL'] = 'qk12_pe_cv'
    import numpy as np
    import baseline, candidate
    hw = bench.hardware_metadata()
    threads = bench.openblas_thread_limit(np)
    if hw['cpu_affinity'] != list(range(20)) or threads != 20:
        raise RuntimeError((hw, threads))
    free = bench.available_memory()
    if free is None or free < 6 * 2**30:
        raise RuntimeError(f'insufficient free memory: {free}')
    data = dict(shape=SHAPE, hardware=hw, blas_threads=threads, numpy=np.__version__, python=sys.version,
                source_sha256={f: hashlib.sha256((SRC / f).read_bytes()).hexdigest() for f in ('baseline.py','candidate.py','bench_sdpa.py')},
                checks=[], rounds=[])

    policy = candidate._stream_blocks
    if args_cli.policy_check:
        data['auto_block'] = policy(*SHAPE[2:], False, False)
        assert data['auto_block'] == (8192, 1024)
        assert policy(8193, 8192, 16384, 16, False, False) == (4096, 1024)
        for masked, causal in ((True, False), (False, True)):
            assert policy(*SHAPE[2:], masked, causal) == (128, 256)
        data['small_checks'] = bench.check_small_inputs(np, candidate.sdpa)

    def select(mode):
        if mode == 'v00':
            return baseline.sdpa
        candidate._stream_blocks = policy if mode == 'auto' else lambda *args: blocks[mode]
        return candidate.sdpa

    # Non-divisible panels, both D:Dv directions, masked rows, and strided inputs.
    for d, dv in [(127, 31), (16, 128)]:
        for kind, causal, stride in [('none', False, 1), ('boolean', True, 2), ('additive', False, 1)]:
            shape = (1, 1, 515, 1031, d, dv)
            args = bench.generate_inputs(np, 732, shape, stride=stride)
            mask_array = bench.generate_mask(np, *shape[2:4], kind, 12)
            opts = dict(attn_mask=mask_array, is_causal=causal)
            ref = baseline.sdpa(*args, **opts)
            errors = {}
            for mode in list(blocks)[1:]:
                actual = select(mode)(*args, **opts)
                bench.check_output(np, actual, ref, [] if kind == 'none' else [0])
                errors[mode] = float(np.max(np.abs(actual-ref)))
            data['checks'].append(dict(shape=shape, mask=kind, causal=causal, stride=stride, max_abs=errors))
    # One warm-up per mode, followed by the position-balanced measurement rounds.
    modes = list(blocks)
    data['blocks'] = blocks
    for i, order in enumerate(orders):
        seed = 120650 + i
        args = bench.generate_inputs(np, seed, SHAPE)
        times, outputs = {}, {}
        for j in order:
            name = modes[j]
            fn = select(name)
            start = perf_counter_ns()
            result = fn(*args)
            times[name] = (perf_counter_ns() - start) / 1e6
            outputs[name] = result
        errors = {}
        for name, result in outputs.items():
            bench.check_output(np, result, outputs['v00'], [])
            errors[name] = float(np.max(np.abs(result-outputs['v00'])))
        data['rounds'].append(dict(seed=seed, warmup=i==0, order=list(times), ms=times, max_abs=errors))
        print(i, times, flush=True)
        del args
    rounds = data['rounds'][1:]
    data['median_ms'] = {m: statistics.median(r['ms'][m] for r in rounds) for m in modes}
    data['median_paired_vs_v00'] = {m: statistics.median(r['ms']['v00']/r['ms'][m] for r in rounds) for m in modes}
    with out.open('x', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(data['median_ms'], data['median_paired_vs_v00'])


if __name__ == '__main__':
    run()
