"""Measure exact causal pruning with rectangular OpenBLAS calls and row tails."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from unittest.mock import patch
import warnings

from bench_hotspots import TASK, bench, candidate, np, pin_cpu
import bench_causal_row_pruning as row_pruning
import _sleef_exp
import _streaming_mask

CASES = row_pruning.CASES[:5]


def rectangles(qi, qj, ki, kj):
    """Yield each partial row, then one rectangle of fully visible rows."""
    full_start = max(qi, kj - 1)
    for row in range(max(qi, ki), full_start):
        yield row, row + 1, row + 1
    if full_start < qj:
        yield full_start, qj, kj


def exact_online(q, k, v, mask, factor, streamed, block_sizes):
    b, h, lq, _ = q.shape
    kept, dv = v.shape[-2:]
    query, key = candidate._scaled_qk(q, k, factor)
    key_t = key.swapaxes(-1, -2)
    value = v.astype(np.float64)
    output = np.empty((b, h, lq, dv), dtype=np.float32)
    qb, kb = block_sizes(b, h, lq, kept, True)
    scores_buffer = np.empty((b, h, qb, kb), dtype=np.float64)
    numerator_buffer = np.empty((b, h, qb, dv), dtype=np.float64)
    contribution_buffer = np.empty_like(numerator_buffer)
    maximum_buffer = np.empty((b, h, qb, 1), dtype=np.float64)
    denominator_buffer = np.empty_like(maximum_buffer)
    boolean = mask is not None and mask.dtype == np.bool_

    for qi in range(0, lq, qb):
        qj = min(qi + qb, lq)
        rows = qj - qi
        last_key = min(kept, qj)
        for ki in range(0, last_key, kb):
            kj = min(ki + kb, last_key)
            if streamed and ki > qi:
                _streaming_mask.check_skipped(mask[..., qi:ki, ki:kj])
            for first, end, stop_key in rectangles(qi, qj, ki, kj):
                scores = scores_buffer[..., :end - first, :stop_key - ki]
                np.matmul(query[..., first:end, :], key_t[..., ki:stop_key], out=scores)
                if mask is not None:
                    bias = mask[..., first:end, ki:stop_key]
                    if boolean:
                        np.copyto(scores, -np.inf, where=~bias)
                    elif streamed:
                        _streaming_mask.add_bias(scores, bias)
                        if stop_key < kj:
                            _streaming_mask.check_skipped(mask[..., first:end, stop_key:kj])
                    else:
                        np.add(scores, bias, out=scores, dtype=np.float64, casting='unsafe')

                row_slice = slice(first - qi, end - qi)
                numerator = numerator_buffer[..., row_slice, :]
                denominator = denominator_buffer[..., row_slice, :]
                maximum = maximum_buffer[..., row_slice, :]
                new_max = scores.max(axis=-1, keepdims=True)
                if ki:
                    np.maximum(maximum, new_max, out=new_max)
                safe_max = np.where(np.isfinite(new_max), new_max, 0.0)
                scores -= safe_max
                _sleef_exp.score_exp(scores)
                block_sum = scores.sum(axis=-1, keepdims=True)
                values = value[..., ki:stop_key, :]
                if ki:
                    maximum -= safe_max
                    np.exp(maximum, out=maximum)
                    denominator *= maximum
                    denominator += block_sum
                    numerator *= maximum
                    contribution = contribution_buffer[..., :end - first, :]
                    np.matmul(scores, values, out=contribution)
                    numerator += contribution
                else:
                    # Key zero is causally visible to every row, even when
                    # the explicit mask leaves some rows with zero weight.
                    denominator[...] = block_sum
                    np.matmul(scores, values, out=numerator)
                maximum[...] = new_max

        if streamed and last_key < mask.shape[-1]:
            _streaming_mask.check_skipped(mask[..., qi:qj, last_key:])
        denominator = denominator_buffer[..., :rows, :]
        numerator = numerator_buffer[..., :rows, :]
        denominator[denominator == 0] = 1.0
        numerator /= denominator
        output[..., qi:qj, :] = numerator
    return output


def make_exact(source):
    ns = {}
    exec(compile(source, '<exact-causal-dispatch>', 'exec'), ns)
    original = ns['_online_sdpa']

    def online(q, k, v, mask, factor, is_causal, streamed=False):
        if is_causal:
            return exact_online(q, k, v, mask, factor, streamed, ns['_online_block_sizes'])
        return original(q, k, v, mask, factor, is_causal, streamed)

    ns['_online_sdpa'] = online
    return ns


def check_edges(source):
    ns = make_exact(source)
    fn = ns['sdpa']
    count = bench.check_small_inputs(np, fn)
    ns.update(_ONLINE_THRESHOLD_BYTES=0, _online_block_sizes=lambda *_: (7, 4))
    rng = np.random.default_rng(103)
    for lq, lk in ((13, 21), (14, 9), (5, 1)):
        arrays = bench.generate_inputs(np, 33, (2, 2, lq, lk, 5, 9), stride=2)
        full = rng.uniform(-1, 1, (2, 2, lq, lk)).astype(np.float32)
        full[..., :2, :] = -np.inf
        for mask in (None, full, full[0, 0].astype(np.float64), full[..., ::-1], full > 0):
            for scale in (-10., 0., 0.5):
                kwargs = dict(attn_mask=mask, is_causal=True, scale=scale)
                supplied = (*arrays, mask) if mask is not None else arrays
                saved = tuple(x.copy() for x in supplied)
                expected = bench.small_reference(np, *arrays, **kwargs)
                result = fn(*arrays, **kwargs)
                bench.check_output(np, result, expected, ())
                np.testing.assert_array_equal(result[np.all(expected == 0, axis=-1)], 0.)
                for a, b in zip(supplied, saved):
                    np.testing.assert_array_equal(a, b)
                count += 1
    arrays = bench.generate_inputs(np, 39, (1, 1, 13, 21, 5, 9))
    for dtype in (np.float32, np.float64):
        # In order: whole-row prefix, partial-row suffix, panel suffix,
        # globally cropped key, and an actually computed position.
        for row, col in ((2, 4), (4, 5), (3, 10), (11, 19), (5, 4)):
            for value in (np.nan, np.inf, -10001., 10001.):
                mask = np.zeros((13, 21), dtype=dtype)
                mask[row, col] = value
                try:
                    fn(*arrays, attn_mask=mask, is_causal=True)
                except ValueError:
                    count += 1
                else:
                    raise AssertionError(f'missed invalid additive mask [{row}, {col}]')
    return count


def trace(case, fns, seed, mask_seed):
    _, shape, kind, causal, zero_fraction = case
    b, h, lq, lk, _, _ = shape
    arrays = bench.generate_inputs(np, seed, shape, zero_fraction)
    mask = bench.generate_mask(np, lq, lk, kind, mask_seed)
    matmul, score_exp = np.matmul, _sleef_exp.score_exp
    counts = {}
    for label, fn in fns.items():
        calls, exp_sizes = [], []

        def record_matmul(left, right, **kwargs):
            calls.append((left.shape[-2], left.shape[-1], right.shape[-1]))
            return matmul(left, right, **kwargs)

        def record_exp(scores):
            exp_sizes.append(scores.size)
            return score_exp(scores)

        with patch.object(np, 'matmul', record_matmul), patch.object(_sleef_exp, 'score_exp', record_exp):
            fn(*arrays, attn_mask=mask, is_causal=causal)
        qk, pv = calls[::2], calls[1::2]
        assert len(qk) == len(pv)
        assert [(m, n) for m, _, n in qk] == [(m, n) for m, n, _ in pv]
        counts[label] = {'calls_per_matmul_stage': len(qk),
                         'score_positions': b * h * sum(m * n for m, _, n in qk)}
        if label == 'exact':
            expected = b * h * sum(min(row + 1, lk) for row in range(lq))
            assert counts[label]['score_positions'] == sum(exp_sizes) == expected
            assert len(exp_sizes) == len(qk)
            counts[label]['score_exp_elements'] = sum(exp_sizes)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('use a new output file')
    pin_cpu(2)
    hardware = bench.hardware_metadata()
    if (hardware.get('cpu_affinity') != [2] or bench.openblas_thread_limit(np) != 1
            or _sleef_exp._KERNEL is None or _streaming_mask._ADD is None or _streaming_mask._CHECK is None):
        raise RuntimeError('requires CPU 2, one OpenBLAS thread and both retained backends')
    paths = [Path(x) for x in (__file__, row_pruning.__file__, bench.__file__, candidate.__file__,
                              _sleef_exp.__file__, _streaming_mask.__file__)]
    paths.extend(f.with_suffix('.dll') for f in paths[-2:])
    reference = subprocess.check_output(['git', 'rev-parse', row_pruning.REFERENCE], cwd=TASK, text=True).strip()
    saved = subprocess.check_output(['git', 'show', f'{reference}:1/candidate.py'], cwd=TASK).decode()
    source = Path(candidate.__file__).read_text(encoding='utf-8')
    if source != saved.replace('\r\n', '\n'):
        raise RuntimeError('live candidate differs from the retained reference')
    warmups, repeats, seed = 2, 8, 20261209
    report = {'experiment': 'exact-causal-pruning', 'reference_commit': reference, 'hardware': hardware,
              'openblas_threads': 1, 'numpy': np.__version__, 'warmups': warmups, 'repeats': repeats,
              'root_seed': seed, 'sha256': {f.relative_to(TASK).as_posix(): sha256(f.read_bytes()).hexdigest() for f in paths},
              'comparators': {'retained': 'ac1b499', 'row_trim': 'previous causal tile row-pruning prototype'},
              'runs': []}
    fns = {'retained': candidate.sdpa, 'row_trim': row_pruning.make_trial(source, True)['sdpa'],
           'exact': make_exact(source)['sdpa']}
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        report['edge_checks'] = check_edges(source)
        for case, rng in zip(CASES, np.random.SeedSequence(seed).spawn(len(CASES))):
            seeds = [int(x) for x in rng.generate_state(warmups + repeats + 1)]
            counts = trace(case, fns, seeds[0], seeds[-1])
            for comparator in ('retained', 'row_trim'):
                pair = {'baseline': (fns[comparator], {}), 'candidate': (fns['exact'], {})}
                row = bench.run_case(np, case, pair, seeds[:-1], seeds[-1], warmups)
                row.update(comparator=comparator, trace=counts,
                           wins=sum(t['latency_ns']['candidate'] < t['latency_ns']['baseline'] for t in row['trials']))
                report['runs'].append(row)
                m = row['median_ns']
                print(f'{case[0]:26} {comparator:9} {m["baseline"]/1e6:8.3f} -> {m["candidate"]/1e6:8.3f} ms '
                      f'{row["speedup"]:.3f}x ({row["wins"]}/{repeats})', flush=True)
            print('  ' + str(counts), flush=True)
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
