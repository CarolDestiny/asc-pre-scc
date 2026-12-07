"""Isolate v09's Winograd algebra from its packed SIMD microkernel."""

import argparse
from functools import partial
from hashlib import sha256
import itertools
import json
from pathlib import Path
from statistics import median
import subprocess
from time import perf_counter_ns

from bench_hotspots import CASES, TASK, bench, candidate, np, pin_cpu
import _sleef_exp
import _streaming_mask

REFERENCE = 'ac1b499'
ORDERS = tuple(itertools.permutations(('matmul', 'winograd1', 'winograd2')))
QK_SHAPES = ((256, 256, 64), (1024, 1024, 64), (2048, 2048, 64), (2048, 256, 64))
SDPA_CASES = ('square2048', 'square2048_additive', 'square2048_boolean_causal', 'large_square1024')


def quadrants(x):
    r, c = (n // 2 for n in x.shape[-2:])
    return x[..., :r, :c], x[..., :r, c:], x[..., r:, :c], x[..., r:, c:]


def workspace(a, b, levels):
    """One set of reusable scratch arrays per depth, shared by sibling calls."""
    prefix = a.shape[:-2]
    m, d = a.shape[-2:]
    n = b.shape[-1]
    result = []
    for depth in range(1, levels + 1):
        ar, ad, bc = m >> depth, d >> depth, n >> depth
        lhs = tuple(np.empty((*prefix, ar, ad), dtype=a.dtype) for _ in range(3))
        # Keep each head's right operand in the same transposed layout as K.T.
        rhs = tuple(np.empty((*prefix, bc, ad), dtype=b.dtype).swapaxes(-2, -1) for _ in range(3))
        tmp = np.empty((*prefix, ar, bc), dtype=a.dtype)
        result.append((lhs, rhs, tmp))
    return result


def recurse(a, b, out, buffers, depth=0):
    if depth == len(buffers):
        np.matmul(a, b, out=out)
        return
    a11, a12, a21, a22 = quadrants(a)
    b11, b12, b21, b22 = quadrants(b)
    c11, c12, c21, c22 = quadrants(out)
    (s1, s2, sa), (t1, t2, tb), p = buffers[depth]
    np.add(a21, a22, out=s1)
    np.subtract(s1, a11, out=s2)
    np.subtract(b12, b11, out=t1)
    np.subtract(b22, t1, out=t2)
    next_depth = depth + 1
    # Reuse output quadrants as partial sums; write only P1/P5/P6 to scratch.
    recurse(a11, b11, c11, buffers, next_depth)  # P0
    recurse(s2, t2, c12, buffers, next_depth)  # P2
    c12 += c11  # U
    np.subtract(a11, a21, out=sa)
    np.subtract(b22, b12, out=tb)
    recurse(sa, tb, c21, buffers, next_depth)  # P3
    c21 += c12  # Vtmp
    recurse(s1, t1, c22, buffers, next_depth)  # P4
    c12 += c22  # W
    c22 += c21
    np.negative(a22, out=sa)
    np.subtract(t2, b21, out=tb)
    recurse(sa, tb, p, buffers, next_depth)  # P5
    c21 += p
    np.subtract(a12, s2, out=sa)
    recurse(sa, b22, p, buffers, next_depth)  # P6
    c12 += p
    recurse(a12, b21, p, buffers, next_depth)  # P1
    c11 += p


def multiply(a, b, out=None, *, levels):
    m, d = a.shape[-2:]
    n = b.shape[-1]
    if min(m, d, n) < (1 << levels) or (m | d | n) % (1 << levels):
        return np.matmul(a, b, out=out)
    if out is None:
        out = np.empty((*a.shape[:-2], m, n), dtype=a.dtype)
    recurse(a, b, out, workspace(a, b, levels))
    return out


def qk_cases(seeds, warmups):
    fns = {'matmul': np.matmul, **{f'winograd{i}': partial(multiply, levels=i) for i in (1, 2)}}
    for m, n, d in QK_SHAPES:
        for prepared in (True, False):
            outputs = tuple(np.empty((m, n), dtype=np.float64) for _ in fns) if prepared else None
            trials, error = [], 0.0
            for i, seed in enumerate(seeds):
                rng = np.random.default_rng(seed)
                q, k = [rng.uniform(-10, 10, (rows, d)).astype(np.float32) for rows in (m, n)]
                a, b = q.astype(np.float64), k.astype(np.float64).T
                order = ORDERS[(i - warmups) % len(ORDERS)]
                times, results = {}, {}
                for slot, label in enumerate(order):
                    fn = fns[label]
                    if prepared:
                        out = outputs[slot]
                        start = perf_counter_ns()
                        actual = fn(a, b, out=out)
                    else:
                        start = perf_counter_ns()
                        actual = fn(q.astype(np.float64), k.astype(np.float64).T)
                    times[label] = perf_counter_ns() - start
                    results[label] = actual
                expected = results['matmul']
                for label in ('winograd1', 'winograd2'):
                    actual = results[label]
                    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9)
                    error = max(error, float(np.max(np.abs(actual - expected))))
                del results, expected, actual
                if i >= warmups:
                    trials.append({'seed': seed, 'order': order, 'latency_ns': times})
            medians = {label: median(t['latency_ns'][label] for t in trials) for label in fns}
            yield {'shape_mnd': [m, n, d], 'scope': 'prepared-QK' if prepared else 'fp32-to-QK',
                   'trials': trials, 'median_ns': medians, 'max_abs_score_error': error,
                   'speedups': {k: medians['matmul'] / medians[k] for k in fns if k != 'matmul'}}


def sdpa_cases(source, seeds, mask_seed, warmups):
    original = 'np.matmul(q_panel, key_t[..., ki:kj], out=scores)'
    if source.count(original) != 1:
        raise RuntimeError('expected exactly one online QK call')
    body = source.replace(original, original.replace('np.matmul', '_winograd'))
    trial = compile(body, '<online-qk-only-winograd>', 'exec')
    for levels in (1, 2):
        namespace = {'_winograd': partial(multiply, levels=levels)}
        exec(trial, namespace)
        fns = {'baseline': (candidate.sdpa, {}), 'candidate': (namespace['sdpa'], {})}
        for name in SDPA_CASES:
            shape, kind, causal, _ = CASES[name]
            cases = (name, shape, kind, causal, 0)
            result = bench.run_case(np, cases, fns, seeds, mask_seed, warmups)
            result['winograd_levels'] = levels
            yield result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error('use a new output path')
    pin_cpu(2)
    hardware = bench.hardware_metadata()
    if (hardware.get('cpu_affinity') != [2] or bench.openblas_thread_limit(np) != 1
            or _sleef_exp._KERNEL is None or _streaming_mask._ADD is None or _streaming_mask._CHECK is None):
        raise RuntimeError('requires CPU 2, one OpenBLAS thread and both retained native helpers')
    source = Path(candidate.__file__).read_text(encoding='utf-8')
    ref = subprocess.check_output(['git', 'rev-parse', REFERENCE], cwd=TASK, text=True).strip()
    expected = subprocess.check_output(['git', 'show', f'{ref}:1/candidate.py'], cwd=TASK).decode()
    if source != expected.replace('\r\n', '\n'):
        raise RuntimeError('live candidate does not match ac1b499')
    warmups, repeats, seed = 4, 12, 20261205
    seeds = [int(x) for x in np.random.SeedSequence(seed).generate_state(warmups + repeats + 1)]
    paths = [Path(f) for f in (__file__, bench.__file__, candidate.__file__, _sleef_exp.__file__, _streaming_mask.__file__)]
    paths.extend(f.with_suffix('.dll') for f in paths[-2:])
    report = {'experiment': 'numpy-only-v09-algebra', 'reference_commit': ref,
              'hardware': hardware, 'numpy': np.__version__, 'threads': 1,
              'seed': seed, 'warmups': warmups, 'repeats': repeats,
              'sha256': {f.relative_to(TASK).as_posix(): sha256(f.read_bytes()).hexdigest() for f in paths},
              'scope': {'prepared-QK': 'FP64 casts and output allocation outside timing; Winograd scratch/encoding included',
                        'fp32-to-QK': 'FP32 to FP64 casts, output allocation and all algebra included',
                        'SDPA': 'online QK only replaced; existing tile size, masks, Softmax and PV unchanged'},
              'qk_cases': [], 'sdpa_cases': []}
    for case in qk_cases(seeds[:-1], warmups):
        report['qk_cases'].append(case)
        print(case['shape_mnd'], case['scope'], case['median_ns'], case['speedups'], flush=True)
    for case in sdpa_cases(source, seeds[:-1], seeds[-1], warmups):
        report['sdpa_cases'].append(case)
        print(case['case'], f"levels={case['winograd_levels']}", case['median_ns'], case['speedup'], flush=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
