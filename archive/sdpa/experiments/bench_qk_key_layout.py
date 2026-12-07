"""Compare online K.T layouts made during the same FP32->FP64 conversion."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess
import warnings

import bench_hotspots as hs
import bench_qk_blocks as blocks
from bench_hotspots import TASK, bench, candidate, np, pin_cpu
import _sleef_exp
import _streaming_mask

REFERENCE = 'ac1b499'
CASES = {**blocks.CASES, 'longq_shortk64': ((1, 1, 4096, 512, 64, 64), 'none', False, 0)}
CONFIGS = (
    ('square2048', None), ('square2048', (512, 256)),
    ('shortq_longk128', None), ('longq_shortk64', None),
    ('large_square1024', None), ('square2048_boolean_causal', (512, 256)),
    ('large_rect_additive_causal', None), ('shape_short64', None),
)
STAGES = ('prepare_fp64', 'qk', 'pv', 'exp', 'softmax_stats', 'mask_apply', 'mask_stream')


def scaled_qk_key_t_c(q, k, factor):
    kt = k.swapaxes(-1, -2)
    if q.shape[-2] <= k.shape[-2]:
        query = np.multiply(q, factor, dtype=np.float64)
        key_t = kt.astype(np.float64, order='C')
    else:
        query = q.astype(np.float64)
        key_t = np.multiply(kt, factor, dtype=np.float64, order='C')
    # Maintain the existing _scaled_qk interface with a metadata-only view.
    return query, key_t.swapaxes(-1, -2)


def configure(fn, transposed, caps):
    fn.__globals__['_online_block_sizes'] = blocks.block_sizes(caps)
    if transposed:
        fn.__globals__['_scaled_qk'] = scaled_qk_key_t_c
    return fn


def implementations(body, source, caps, profiled):
    fns, stages = {}, {}
    for label, transposed in (('baseline', False), ('candidate', True)):
        if profiled:
            fn, ledger = hs.load_instrumented(source)
            fns[label], stages[label] = recording(configure(fn, transposed, caps), ledger)
        else:
            ns = {}
            exec(body, ns)
            fns[label] = configure(ns['sdpa'], transposed, caps)
    return fns, stages


def recording(fn, ledger):
    rows = []

    def measured(*args, **kwargs):
        ledger[:] = [0] * len(ledger)
        result = fn(*args, **kwargs)
        record = {s: ledger[hs.STAGE_INDEX[s]] for s in STAGES}
        record['qk_and_prepare'] = record['qk'] + record['prepare_fp64']
        rows.append(record)
        return result

    return measured, rows


def layout_checks(case, caps, seeds):
    name, shape, _, causal, _ = case
    q, k, _ = bench.generate_inputs(np, seeds[0], shape)
    b, h, lq, d = q.shape
    lk = k.shape[-2]
    kept = min(lq, lk) if causal else lk
    if 8 * b * h * lq * kept < candidate._ONLINE_THRESHOLD_BYTES:
        return {'path': 'dense', 'block': None}
    panels = blocks.block_sizes(caps)(b, h, lq, kept, causal)
    old_qk = candidate._scaled_qk
    layout = {'path': 'online', 'block': panels,
              'scaled_operand': 'Q' if lq <= kept else 'K', 'key_t_strides_bytes': {}}
    for which, fn in (('baseline', old_qk), ('candidate', scaled_qk_key_t_c)):
        x, y = fn(q, k[..., :kept, :], 1 / np.sqrt(d))
        kt = y.swapaxes(-1, -2)
        layout['key_t_strides_bytes'][which] = {'full': kt.strides, 'first_tile': kt[..., :panels[1]].strides}
        if which == 'baseline':
            old_q, old_k = x, y
        else:
            assert kt.flags.c_contiguous
            np.testing.assert_array_equal(old_q, x)
            np.testing.assert_array_equal(old_k, y)
    assert layout['key_t_strides_bytes']['baseline'] != layout['key_t_strides_bytes']['candidate'], name
    return layout


def run(name, caps, body, source, seeds, mask_seed, warmups):
    case = (name, *CASES[name])
    layout = layout_checks(case, caps, seeds)
    result = {'case': name, 'caps': caps, 'layout': layout}
    for profile in (False, True):
        if profile and layout['path'] != 'online':
            break
        label = 'diagnostic' if profile else 'plain'
        fns, stage_rows = implementations(body, source, caps, profile)
        pair = bench.run_case(np, case, {k: (fn, {}) for k, fn in fns.items()}, seeds, mask_seed, warmups)
        if profile:
            assert all(len(rows) == len(seeds) for rows in stage_rows.values())
            for i, trial in enumerate(pair['trials'], warmups):
                trial['stages_ns'] = {k: rows[i] for k, rows in stage_rows.items()}
            pair['stage_median_ns'] = {k: {s: median(row[s] for row in rows[warmups:]) for s in rows[0]}
                                       for k, rows in stage_rows.items()}
        result[label] = pair
    measured = result['plain']
    ts = measured['trials']
    result['wins'] = sum(t['latency_ns']['candidate'] < t['latency_ns']['baseline'] for t in ts)
    m = measured['median_ns']
    print(f'{name:28} {str(layout["block"]):12} {m["baseline"]/1e6:7.3f} -> {m["candidate"]/1e6:7.3f} ms '
          f'{measured["speedup"]:.3f}x {result["wins"]}/{len(ts)}', flush=True)
    if 'diagnostic' in result:
        diag = result['diagnostic']['stage_median_ns']
        print('  ' + '  '.join(f'{s}: {diag["baseline"][s]/1e6:.3f}->{diag["candidate"][s]/1e6:.3f} ms'
                                for s in ('prepare_fp64', 'qk', 'qk_and_prepare')), flush=True)
    return result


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
        raise RuntimeError('requires CPU 2, one OpenBLAS thread and both retained native backends')
    source = Path(candidate.__file__).read_bytes()
    ref = subprocess.check_output(['git', 'rev-parse', REFERENCE], cwd=TASK, text=True).strip()
    old = subprocess.check_output(['git', 'show', f'{ref}:1/candidate.py'], cwd=TASK)
    if source.replace(b'\r\n', b'\n') != old.replace(b'\r\n', b'\n'):
        raise RuntimeError('live candidate does not match ac1b499')
    body = compile(source, '<key-layout-trial>', 'exec')
    paths = [Path(f) for f in (__file__, blocks.__file__, hs.__file__, bench.__file__, candidate.__file__,
                              _sleef_exp.__file__, _streaming_mask.__file__)]
    paths += [f.with_suffix('.dll') for f in paths[-2:]]
    # Explicitly recheck the scalar-scale fixture in the online trial body too.
    warmups, repeats, seed = 4, 16, 20261207
    report = {'experiment': 'qk-key-t-c-layout', 'reference_commit': ref, 'numpy': np.__version__,
              'openblas_threads': 1, 'hardware': hw, 'warmups': warmups, 'repeats': repeats, 'root_seed': seed,
              'sha256': {f.relative_to(TASK).as_posix(): sha256(f.read_bytes()).hexdigest() for f in paths},
              'scope': {'plain': 'paired whole SDPA, no stage timers',
                        'prepare_fp64': 'Q/K conversion, prescale and transpose views inside online path',
                        'qk_and_prepare': 'per-trial sum of preparation and QK matmul stages; no extra workspace timing',
                        'layouts': 'same tiles; C order for full K.T on trial, with one FP64 destination; no explicit BLAS packing'},
              'runs': []}
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        qkv = bench.generate_inputs(np, 933, (2, 2, 13, 21, 32, 7), stride=2)
        fns, _ = implementations(body, source, None, False)
        report['small_checks'] = {k: bench.check_small_inputs(np, fn) for k, fn in fns.items()}
        for fn in fns.values():
            fn.__globals__['_ONLINE_THRESHOLD_BYTES'] = 0
        checks = 0
        for scale in (-10., 0., 0.25):
            for causal in (False, True):
                for arrays in (qkv, (qkv[0], qkv[1][..., :9, :], qkv[2][..., :9, :])):
                    mask = bench.generate_mask(np, arrays[0].shape[-2], arrays[1].shape[-2], 'additive', 7)
                    kwargs = dict(scale=scale, is_causal=causal, attn_mask=mask)
                    expected = bench.small_reference(np, *arrays, **kwargs)
                    for fn in fns.values():
                        bench.check_output(np, fn(*arrays, **kwargs), expected, (0,))
                    checks += 1
        report['forced_online_cases'] = checks
        for (name, caps), rng in zip(CONFIGS, np.random.SeedSequence(seed).spawn(len(CONFIGS))):
            s = [int(x) for x in rng.generate_state(warmups + repeats + 1)]
            report['runs'].append(run(name, caps, body, source, s[:-1], s[-1], warmups))
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
