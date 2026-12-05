"""Benchmark row-prefix pruning within the retained online causal tiles."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from unittest.mock import patch
import warnings

from bench_hotspots import TASK, bench, candidate, np, pin_cpu
import _sleef_exp
import _streaming_mask

REFERENCE = 'ac1b499'
SQUARE = (1, 1, 2048, 2048, 64, 64)
RECT = (1, 4, 1024, 2048, 64, 64)
CASES = (
    ('square_causal', SQUARE, 'none', True, 0),
    ('square_boolean_causal', SQUARE, 'boolean', True, 0),
    ('square_additive_causal', SQUARE, 'additive', True, 0),
    ('rect_additive_causal', RECT, 'additive', True, 0),
    ('odd_rect_additive_causal', (1, 1, 1537, 1793, 64, 64), 'additive', True, 0),
    ('short_key_causal', (1, 1, 4096, 512, 64, 64), 'none', True, 0),
    ('square_unmasked', SQUARE, 'none', False, 0),
)


def make_trial(source, trim):
    def replace(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise RuntimeError(f'unexpected retained source near {old!r}')
        source = source.replace(old, new, 1)

    first = source.index('def _online_sdpa(')
    last = source.index('\ndef sdpa(', first)
    original = source[first:last]
    trial = original.replace('def _online_sdpa(', 'def _online_causal_trial(', 1)
    trial = trial.replace('''            scores = workspace[..., :rows, :kj - ki]
            np.matmul(q_panel, key_t[..., ki:kj], out=scores)
            causal_overlap = is_causal and kj > qi + 1''', '''            active_qi = max(qi, ki) if _trim_rows else qi
            skip = active_qi - qi
            if streamed and skip:
                _streaming_mask.check_skipped(mask[..., qi:active_qi, ki:kj])
            active_rows = qj - active_qi
            scores = workspace[..., :active_rows, :kj - ki]
            active_query = q_panel[..., skip:, :] if skip else q_panel
            np.matmul(active_query, key_t[..., ki:kj], out=scores)
            causal_overlap = kj > active_qi + 1''')
    trial = trial.replace('positions[qi:qj, None]', 'positions[active_qi:qj, None]')
    trial = trial.replace('mask[0, 0, qi:qj, ki:kj]', 'mask[0, 0, active_qi:qj, ki:kj]')
    trial = trial.replace('mask[..., qi:qj, ki:kj]', 'mask[..., active_qi:qj, ki:kj]')
    old_merge = '''            if ki:
                np.maximum(running_max, new_max, out=new_max)'''
    assert trial.count(old_merge) == 1
    trial = trial.replace(old_merge, '''            if ki:
                old_max = running_max[..., skip:, :] if skip else running_max
                np.maximum(old_max, new_max, out=new_max)''')
    old_update = '''                running_max -= safe_max
                np.exp(running_max, out=running_max)
                denominator *= running_max
                denominator += block_sum
                numerator *= running_max
                contribution = contribution_buffer[..., :rows, :]
                np.matmul(scores, value[..., ki:kj, :], out=contribution)
                numerator += contribution
            else:
                denominator = block_sum
                np.matmul(scores, value[..., ki:kj, :], out=numerator)
            running_max = new_max'''
    assert trial.count(old_update) == 1
    trial = trial.replace(old_update, '''                active_denominator = denominator[..., skip:, :] if skip else denominator
                active_numerator = numerator[..., skip:, :] if skip else numerator
                old_max -= safe_max
                np.exp(old_max, out=old_max)
                active_denominator *= old_max
                active_denominator += block_sum
                active_numerator *= old_max
                contribution = contribution_buffer[..., :active_rows, :]
                np.matmul(scores, value[..., ki:kj, :], out=contribution)
                active_numerator += contribution
                old_max[...] = new_max
            else:
                # The first key tile covers all rows, including fully masked ones.
                denominator = block_sum
                np.matmul(scores, value[..., ki:kj, :], out=numerator)
                running_max = new_max''')
    assert trial.count('active_qi =') == 1 and trial.count('check_skipped(') == 2
    replace(original, original + '\n\n' + trial)
    replace('        return _online_sdpa(q, k, v, mask, factor, is_causal, streamed)',
            '''        if is_causal:
            return _online_causal_trial(q, k, v, mask, factor, is_causal, streamed)
        return _online_sdpa(q, k, v, mask, factor, is_causal, streamed)''')
    ns = {'_trim_rows': trim}
    exec(compile(source, '<causal-row-pruning>', 'exec'), ns)
    return ns


def geometry(case, trim):
    _, (b, h, lq, lk, _, _), _, causal, _ = case
    kept = min(lq, lk) if causal else lk
    qblock, kblock = candidate._online_block_sizes(b, h, lq, kept, causal)
    calls = 0
    computed = 0
    cropped_tiles = 0
    for qi in range(0, lq, qblock):
        qj = min(qi + qblock, lq)
        end = min(kept, qj) if causal else kept
        for ki in range(0, end, kblock):
            kj = min(ki + kblock, end)
            first = max(qi, ki) if trim and causal else qi
            calls += 1
            computed += b * h * (qj - first) * (kj - ki)
            cropped_tiles += first > qi
    return {'block': [qblock, kblock], 'matmul_calls_per_stage': calls,
            'computed_scores': computed, 'cropped_tiles': cropped_tiles}


def check_edges(source):
    ns = make_trial(source, True)
    ns.update(_ONLINE_THRESHOLD_BYTES=0, _online_block_sizes=lambda *_: (7, 4))
    fn = ns['sdpa']
    ref = make_trial(source, False)
    ref.update(_ONLINE_THRESHOLD_BYTES=0, _online_block_sizes=lambda *_: (7, 4))
    count = bench.check_small_inputs(np, fn)
    rng = np.random.default_rng(75)
    for lq, lk in ((13, 21), (14, 9), (5, 1)):
        qkv = bench.generate_inputs(np, 71, (2, 2, lq, lk, 5, 9), stride=2)
        full = rng.uniform(-1, 1, (2, 2, lq, lk)).astype(np.float32)
        full[..., :2, :] = -np.inf
        masks = (None, full, full[0, 0].astype(np.float64), full[..., ::-1], full[0, 0] > 0, full > 0)
        for mask in masks:
            for scale in (-10., 0., 0.5):
                kwargs = dict(attn_mask=mask, is_causal=True, scale=scale)
                supplied = (*qkv, mask) if mask is not None else qkv
                saved = [x.copy() for x in supplied]
                expected = bench.small_reference(np, *qkv, **kwargs)
                out = fn(*qkv, **kwargs)
                bench.check_output(np, out, expected, ())
                np.testing.assert_array_equal(out[np.all(expected == 0, axis=-1)], 0.)
                for x, before in zip(supplied, saved):
                    np.testing.assert_array_equal(x, before)
                count += 1
    qkv = bench.generate_inputs(np, 73, (2, 2, 13, 21, 5, 9))
    for dtype in (np.float32, np.float64):
        mask = np.zeros((13, 21), dtype=dtype)
        with patch.object(_streaming_mask, 'check_skipped', wraps=_streaming_mask.check_skipped) as check:
            result = fn(*qkv, attn_mask=mask, is_causal=True)
            assert check.call_count > 2  # panel suffixes plus tile row prefixes
        np.testing.assert_array_equal(result, ref['sdpa'](*qkv, attn_mask=mask, is_causal=True))
        with patch.object(_streaming_mask, '_ADD', None):
            np.testing.assert_array_equal(result, fn(*qkv, attn_mask=mask, is_causal=True))
        count += 2
        # Inside a pruned row prefix, a retained lane, a skipped panel suffix,
        # and a key outside the global crop, respectively.
        for row, col in ((2, 4), (5, 4), (3, 10), (11, 19)):
            for value in (np.nan, np.inf, -10001., 10001.):
                invalid = mask.copy()
                invalid[row, col] = value
                try:
                    fn(*qkv, attn_mask=invalid, is_causal=True)
                except ValueError:
                    count += 1
                else:
                    raise AssertionError(f'missed invalid mask [{row}, {col}] = {value}')
    return count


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
    source_path = Path(candidate.__file__)
    source = source_path.read_text(encoding='utf-8')
    ref = subprocess.check_output(['git', 'rev-parse', REFERENCE], cwd=TASK, text=True).strip()
    expected = subprocess.check_output(['git', 'show', f'{ref}:1/candidate.py'], cwd=TASK).decode()
    if source != expected.replace('\r\n', '\n'):
        raise RuntimeError('live candidate does not match ac1b499')
    paths = [Path(x) for x in (__file__, bench.__file__, source_path, _sleef_exp.__file__, _streaming_mask.__file__)]
    paths.extend(f.with_suffix('.dll') for f in paths[-2:])
    warmups, repeats, seed = 4, 12, 20261208
    report = {'experiment': 'causal-row-prefix-pruning', 'reference_commit': ref,
              'hardware': hardware, 'openblas_threads': 1, 'numpy': np.__version__,
              'warmups': warmups, 'repeats': repeats, 'root_seed': seed,
              'sha256': {f.relative_to(TASK).as_posix(): sha256(f.read_bytes()).hexdigest() for f in paths},
              'runs': []}
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        report['edge_checks'] = check_edges(source)
        trim, control = (make_trial(source, enabled)['sdpa'] for enabled in (True, False))
        for case, seq in zip(CASES, np.random.SeedSequence(seed).spawn(len(CASES))):
            state = [int(x) for x in seq.generate_state(warmups + repeats + 1)]
            variants = [('trim', candidate.sdpa, trim)]
            if case[0] in ('square_boolean_causal', 'rect_additive_causal'):
                variants += [('uncropped_control', candidate.sdpa, control), ('trim_vs_uncropped', control, trim)]
            for variant, before, after in variants:
                labels = {'baseline': (before, {}), 'candidate': (after, {})}
                result = bench.run_case(np, case, labels, state[:-1], state[-1], warmups)
                old = geometry(case, False)
                new = geometry(case, variant != 'uncropped_control')
                wins = sum(t['latency_ns']['candidate'] < t['latency_ns']['baseline'] for t in result['trials'])
                result.update(variant=variant, baseline_geometry=old, candidate_geometry=new, wins=wins)
                report['runs'].append(result)
                m = result['median_ns']
                print(f'{case[0]:26} {variant:19} {m["baseline"]/1e6:7.3f} -> {m["candidate"]/1e6:7.3f} ms '
                      f'{result["speedup"]:.3f}x {wins}/{repeats}, scores {old["computed_scores"]} -> {new["computed_scores"]}', flush=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
