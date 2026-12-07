"""Compare independent online Q/K block caps without changing candidate.py."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess
import warnings

import bench_hotspots as hs
from bench_hotspots import TASK, bench, candidate, np, pin_cpu
import _sleef_exp
import _streaming_mask

REFERENCE = 'ac1b499'
CONFIGS = (None, (1024, 256), (512, 256), (1024, 128), (1024, 512))
CASES = {**hs.CASES, **{name: rest for name, *rest in bench.CASES}}
CHECKS = ('square2048', 'shortq_longk128', 'large_square1024', 'square2048_boolean_causal',
          'large_rect_additive_causal', 'shape_short64')
BASE_BLOCKS = candidate._online_block_sizes
WORKSPACE = candidate._SCORE_WORKSPACE_BYTES


def block_sizes(caps):
    if caps is None:
        return BASE_BLOCKS
    qcap, kcap = caps

    def sizes(b, h, lq, kept, is_causal=False):
        k = min(kcap, kept, max(1, WORKSPACE // (8 * b * h)))
        q = min(qcap, lq, max(1, WORKSPACE // (8 * b * h * k)))
        if is_causal and 1024 <= kept <= q:
            q = (kept + 1) // 2
        return q, k

    return sizes


def geometry(name, caps):
    shape, _, causal, _ = CASES[name]
    b, h, lq, lk, d, _ = shape
    kept = min(lq, lk) if causal else lk
    if 8 * b * h * lq * kept < candidate._ONLINE_THRESHOLD_BYTES:
        return {'path': 'dense', 'block': [lq, lk], 'qk_calls': 1,
                'computed_scores': b * h * lq * lk, 'matmul_flops': 2 * d * b * h * lq * lk,
                'score_workspace_bytes': 8 * b * h * lq * lk, 'tile_shapes': [[lq, lk, 1]]}
    q, k = block_sizes(caps)(b, h, lq, kept, causal)
    tiles = Counter()
    for qi in range(0, lq, q):
        qj = min(qi + q, lq)
        last = min(kept, qj) if causal else kept
        for ki in range(0, last, k):
            tiles[qj - qi, min(k, last - ki)] += 1
    scores = b * h * sum(m * n * calls for (m, n), calls in tiles.items())
    return {'path': 'online', 'block': [q, k], 'qk_calls': sum(tiles.values()),
            'computed_scores': scores, 'matmul_flops': 2 * d * scores,
            'score_workspace_bytes': 8 * b * h * q * k,
            'tile_shapes': [[m, n, count] for (m, n), count in sorted(tiles.items())]}


def plain(body, caps):
    if caps is None:
        return candidate.sdpa
    ns = {}
    exec(body, ns)
    ns['_online_block_sizes'] = block_sizes(caps)
    return ns['sdpa']


def profile(source, caps):
    inner, ledger = hs.load_instrumented(source)
    inner.__globals__['_online_block_sizes'] = block_sizes(caps)
    records = []

    def timed(*arrays, **kwargs):
        ledger[:] = [0] * len(ledger)
        out = inner(*arrays, **kwargs)
        stages = {name: ledger[hs.STAGE_INDEX[name]] for name in ('qk', 'prepare_fp64', 'qk_workspace', 'pv', 'exp', 'softmax_stats', 'online_merge')}
        stages['qk_with_prep'] = stages['qk'] + stages['prepare_fp64'] + stages['qk_workspace']
        records.append(stages)
        return out

    return timed, records


def timed_case(name, fns, seeds, mask_seed, warmups):
    return bench.run_case(np, (name, *CASES[name]), {k: (fn, {}) for k, fn in fns.items()}, seeds, mask_seed, warmups)


def experiment(round_name, name, caps, body, source, seeds, mask_seed, warmups):
    old_geo, new_geo = geometry(name, None), geometry(name, caps)
    report = {'round': round_name, 'case': name, 'caps': caps, 'baseline_geometry': old_geo, 'trial_geometry': new_geo}
    label = 'retained replicate' if caps is None else str(caps)
    if caps is not None and old_geo == new_geo:
        report['equal_geometry'] = True
        print(f'{round_name:7} {name:26} {label:18} unchanged geometry {old_geo["block"]}', flush=True)
        if old_geo['path'] == 'dense':
            a, k, v = bench.generate_inputs(np, seeds[-1], CASES[name][0])
            np.testing.assert_array_equal(candidate.sdpa(a, k, v), plain(body, caps)(a, k, v))
            report['checked_dense_output_bitwise'] = True
        return report
    fns = {'baseline': candidate.sdpa, 'candidate': plain(body, caps)}
    report['plain'] = timed_case(name, fns, seeds, mask_seed, warmups)
    fns, all_stages = {}, {}
    for key, c in (('baseline', None), ('candidate', caps)):
        fns[key], all_stages[key] = profile(source, c)
    # The stage sums are reported from a separate paired diagnostic. The
    # public full-call speedup always uses the uninstrumented pair above.
    diag = timed_case(name, fns, seeds, mask_seed, warmups)
    for key in fns:
        assert len(all_stages[key]) == len(seeds)
    for i, trial in enumerate(diag['trials'], warmups):
        trial['stages_ns'] = {key: all_stages[key][i] for key in fns}
    diag['stage_median_ns'] = {key: {stage: median(row[stage] for row in rows[warmups:])
                                    for stage in rows[0]} for key, rows in all_stages.items()}
    report['diagnostic'] = diag
    result = report['plain']
    m = result['median_ns']
    report['wins'] = sum(t['latency_ns']['candidate'] < t['latency_ns']['baseline'] for t in result['trials'])
    print(f'{round_name:7} {name:26} {label:18} {m["baseline"]/1e6:7.3f} -> {m["candidate"]/1e6:7.3f} ms '
          f'{result["speedup"]:.3f}x {report["wins"]}/{len(result["trials"])} scores={new_geo["computed_scores"]}', flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error('use a new output file')
    pin_cpu(2)
    hw = bench.hardware_metadata()
    if (hw.get('cpu_affinity') != [2] or bench.openblas_thread_limit(np) != 1
            or _sleef_exp._KERNEL is None or _streaming_mask._ADD is None or _streaming_mask._CHECK is None):
        raise RuntimeError('requires CPU 2, one OpenBLAS thread, and the retained native backends')
    source = Path(candidate.__file__).read_bytes()
    ref = subprocess.check_output(['git', 'rev-parse', REFERENCE], cwd=TASK, text=True).strip()
    old = subprocess.check_output(['git', 'show', f'{ref}:1/candidate.py'], cwd=TASK)
    if source.replace(b'\r\n', b'\n') != old.replace(b'\r\n', b'\n'):
        raise RuntimeError('live candidate does not match ac1b499')
    body = compile(source, '<block-cap-trial>', 'exec')
    # Isolate the allocation of the score workspace from generic setup.
    ranges = hs.STREAM_RANGES['_online_sdpa']
    assert (50, 58, 'setup') in ranges
    hs.STREAM_RANGES['_online_sdpa'] = tuple(part for r in ranges for part in (
        ((50, 51, 'setup'), (52, 52, 'qk_workspace'), (53, 58, 'setup')) if r == (50, 58, 'setup') else (r,)))
    hs.STAGES += ('qk_workspace',)
    hs.STAGE_INDEX['qk_workspace'] = len(hs.STAGES) - 1
    files = [Path(f) for f in (__file__, hs.__file__, bench.__file__, candidate.__file__, _sleef_exp.__file__, _streaming_mask.__file__)]
    files += [f.with_suffix('.dll') for f in files[-2:]]
    warmups, repeats = 3, 12
    seeds = {'sweep': 20261205, 'retest': 20261206}
    report = {'experiment': 'online-qk-block-cap-sweep', 'reference_commit': ref,
              'numpy': np.__version__, 'hardware': hw, 'openblas_threads': 1, 'warmups': warmups, 'repeats': repeats,
              'root_seeds': seeds, 'score_workspace_limit_bytes': WORKSPACE,
              'sha256': {f.relative_to(TASK).as_posix(): sha256(f.read_bytes()).hexdigest() for f in files},
              'qk_scope': {'qk': 'sum of timed matmul calls within intact SDPA, prepared FP64 inputs and out workspace',
                           'qk_with_prep': 'per-trial sum of qk, Q/K conversion/prescale/key transpose and np.empty score workspace; excludes generic setup and loop slicing',
                           'plain': 'separate, uninstrumented whole SDPA'},
              'runs': []}

    def run(round_name, name, caps, index):
        rng = np.random.SeedSequence([seeds[round_name], index])
        state = [int(x) for x in rng.generate_state(warmups + repeats + 1)]
        result = experiment(round_name, name, caps, body, source, state[:-1], state[-1], warmups)
        report['runs'].append(result)
        return result

    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        report['small_checks'] = {str(c): bench.check_small_inputs(np, plain(body, c)) for c in CONFIGS}
        trials = [run('sweep', 'square2048', caps, 0) for caps in CONFIGS]
        selected = sorted(trials[1:], key=lambda row: row['plain']['speedup'], reverse=True)[:2]
        report['selected_for_retest'] = [row['caps'] for row in selected]
        for i, name in enumerate(CHECKS):
            for row in selected:
                run('retest', name, row['caps'], i)
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
