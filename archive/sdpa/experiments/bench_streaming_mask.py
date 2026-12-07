"""A/B test fused additive-mask validation and application against 4e2859d."""

import argparse
import ctypes
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from unittest.mock import patch
import warnings

from bench_hotspots import CASES, TASK, bench, candidate, np, pin_cpu
import _sleef_exp

REFERENCE = '4e2859d'
SQUARE = (1, 1, 2048, 2048, 64, 64)
CASES = {
    'square2048_additive64': (SQUARE, 'additive', False, np.float64),
    'square2048_additive32': (SQUARE, 'additive', False, np.float32),
    'square2048_additive_causal': (SQUARE, 'additive', True, np.float64),
    'heads4_additive_shared': ((1, 4, 1024, 1024, 64, 64), 'additive', False, np.float64),
    'rect_cropped_additive_causal': ((1, 4, 1024, 2048, 64, 64), 'additive', True, np.float64),
    'odd_rect_additive_causal': ((1, 1, 1537, 1793, 64, 64), 'additive', True, np.float32),
    'small_additive': (*CASES['mask_additive'][:3], np.float64),
    'square2048_unmasked': (SQUARE, 'none', False, np.float64),
    'square2048_boolean_causal': (SQUARE, 'boolean', True, np.bool_),
}


def supported(mask, lq, lk):
    return (mask.flags.aligned and 2 <= mask.ndim <= 4 and mask.shape[-2:] == (lq, lk)
            and mask.dtype in (np.dtype(np.float64), np.dtype(np.float32))
            and mask.strides[-1] == mask.itemsize and mask.strides[-2] >= lk * mask.itemsize
            and all(s >= 0 and s % mask.itemsize == 0 for s in mask.strides))


def make_trial(source, dll_path):
    dll = ctypes.CDLL(str(dll_path.resolve()))
    fused = dll.stream_mask_add
    fused.argtypes = (ctypes.c_void_p,) * 2 + (ctypes.c_size_t,) * 11
    fused.restype = ctypes.c_int
    check = dll.stream_mask_check
    check.argtypes = (ctypes.c_void_p,) + (ctypes.c_size_t,) * 8
    check.restype = ctypes.c_int

    def stride_elements(x):
        sb, sh, sr, _ = x.strides
        w = x.itemsize
        return sb // w, sh // w, sr // w

    def add_bias(scores, bias):
        if fused(scores.ctypes.data, bias.ctypes.data, bias.itemsize, *bias.shape,
                 *stride_elements(scores), *stride_elements(bias)):
            raise ValueError('invalid additive mask')

    def check_skipped(bias):
        if check(bias.ctypes.data, bias.itemsize, *bias.shape, *stride_elements(bias)):
            raise ValueError('invalid additive mask')

    def prepare(attn_mask, b, h, lq, lk, kept, validate):
        mask = np.asarray(attn_mask)
        if supported(mask, lq, lk):
            # Retain the full key dimension for validation of uncomputed suffixes.
            return np.broadcast_to(mask, (b, h, lq, lk)), True
        return np.broadcast_to(validate(mask), (b, h, lq, lk))[..., :kept], False

    def replace(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise RuntimeError('unexpected retained source; verify trial injection')
        source = source.replace(old, new, 1)

    replace('def _online_sdpa(q, k, v, mask, factor, is_causal):',
            'def _online_sdpa(q, k, v, mask, factor, is_causal, streamed=False):')
    replace('                    else:\n                        np.add(scores, bias, out=scores, dtype=np.float64, casting="unsafe")',
            '                    elif streamed:\n                        add_bias(scores, bias)\n'
            '                    else:\n                        np.add(scores, bias, out=scores, dtype=np.float64, casting="unsafe")')
    replace('        denominator[denominator == 0] = 1.0',
            '        if streamed and last_key < mask.shape[-1]:\n'
            '            check_skipped(mask[..., qi:qj, last_key:])\n'
            '        denominator[denominator == 0] = 1.0')
    replace('''        mask = None
        if attn_mask is not None:
            mask = _validated_mask(attn_mask)
            # Broadcast and validate against the original Lk before slicing.
            mask = np.broadcast_to(mask, (b, h, lq, lk))[..., :kept_keys]
        return _online_sdpa(q, k, v, mask, factor, is_causal)''',
            '''        mask, streamed = None, False
        if attn_mask is not None:
            mask, streamed = prepare(attn_mask, b, h, lq, lk, kept_keys, _validated_mask)
        return _online_sdpa(q, k, v, mask, factor, is_causal, streamed)''')
    namespace = {'prepare': prepare, 'add_bias': add_bias, 'check_skipped': check_skipped}
    exec(compile(source, '<streaming-mask-trial>', 'exec'), namespace)
    return namespace, source


def check_edges(reference, trial, keep):
    rng = np.random.default_rng(939)
    checked = 0
    # Force the online path and several key/query blocks on cheap fixtures.
    for ns in (reference, trial):
        ns['_ONLINE_THRESHOLD_BYTES'] = 0
        ns['_KEY_BLOCK'] = 8
        ns['_SCORE_WORKSPACE_BYTES'] = 8 * 2 * 2 * 8 * 7
    shape = (2, 2, 13, 21, 5, 3)
    qkv = bench.generate_inputs(np, 77, shape, stride=2)
    expected, current = reference['sdpa'], trial['sdpa']
    try:
        for dtype in (np.float32, np.float64):
            base = rng.uniform(-2, 2, (2, 2, 13, 21)).astype(dtype)
            base[..., 0, :] = -np.inf
            base[..., 1, 0:2] = (-1e4, 1e4)
            for mask in (base, base[0], base[0, 0], np.broadcast_to(base[0, 0], base.shape),
                         base.astype(np.float16), base[..., ::-1], np.asfortranarray(base), base[0, 0, 1]):
                original = mask.copy()
                for causal in (False, True):
                    kwargs = dict(attn_mask=mask, is_causal=causal, scale=-10.)
                    ref = expected(*qkv, **kwargs)
                    out = current(*qkv, **kwargs)
                    bench.check_output(np, out, ref, ())
                    np.testing.assert_array_equal(out[np.all(ref == 0, axis=-1)], 0.)
                    np.testing.assert_array_equal(mask, original)
                    checked += 1
            # Used vector lane, used scalar lane, skipped in early panel, globally cropped.
            for row, col in ((5, 4), (4, 6), (4, 10), (9, 19)):
                for val in (np.nan, np.inf, -10001., 10001.):
                    invalid = base[0, 0].copy()
                    invalid[row, col] = val
                    for fn in (expected, current):
                        try:
                            fn(*qkv, attn_mask=invalid, is_causal=True)
                        except ValueError:
                            pass
                        else:
                            raise AssertionError(f'missed invalid mask at {row, col}: {val}')
                    checked += 1
    finally:
        for ns, saved in zip((reference, trial), keep):
            ns.update(saved)
    return checked


def check_integrated(reference, native):
    shape = (1, 1, 1537, 1793, 8, 3)
    qkv = bench.generate_inputs(np, 81, shape)
    mask = bench.generate_mask(np, *shape[2:4], 'additive', 7)
    kwargs = dict(attn_mask=mask, is_causal=True)
    expected = reference(*qkv, **kwargs)
    with patch.object(native, 'add_bias', wraps=native.add_bias) as add, patch.object(
            native, 'check_skipped', wraps=native.check_skipped) as check:
        result = candidate.sdpa(*qkv, **kwargs)
        assert add.call_count > 0 and check.call_count > 0
        np.testing.assert_array_equal(result, expected)
    with patch.object(native, '_ADD', None), patch.object(native, '_CHECK', None):
        np.testing.assert_array_equal(candidate.sdpa(*qkv, **kwargs), expected)
    with patch.object(Path, 'is_file', return_value=False):
        assert native._load_kernels() == (None, None)
    with patch.dict(np._core._multiarray_umath.__cpu_features__, {'AVX2': False}):
        assert native._load_kernels() == (None, None)
    return 4


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dll', type=Path, help='run the isolated prototype')
    mode.add_argument('--integrated', action='store_true', help='run the public candidate with its optional DLL')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--case', action='append', choices=CASES)
    p.add_argument('--repeats', type=int, default=12)
    p.add_argument('--seed', type=int, default=20261230)
    args = p.parse_args()
    if args.output.exists() or args.repeats < 4 or args.repeats % 2:
        p.error('require new output path and even repeats >= 4')
    pin_cpu(2)
    hw = bench.hardware_metadata()
    features = np._core._multiarray_umath.__cpu_features__
    if (hw.get('cpu_affinity') != [2] or bench.openblas_thread_limit(np) != 1
            or _sleef_exp._KERNEL is None or not features.get('AVX2')):
        raise RuntimeError('need CPU 2, one OpenBLAS thread, AVX2 and the SLEEF backend')
    ref = subprocess.check_output(['git', 'rev-parse', REFERENCE], cwd=TASK, text=True).strip()
    src = subprocess.check_output(['git', 'show', f'{ref}:1/candidate.py'], cwd=TASK)
    reference = {}
    exec(compile(src, '<retained-sleef-candidate>', 'exec'), reference)
    sources = [__file__, Path(__file__).with_name('streaming_mask.cpp'), bench.__file__, _sleef_exp.__file__]
    if args.integrated:
        import _streaming_mask as native

        if native._ADD is None or native._CHECK is None:
            p.error('the integrated streaming-mask DLL must load')
        trial, new_src = vars(candidate), Path(candidate.__file__).read_text(encoding='utf-8')
        dll_path = Path(native.__file__).with_suffix('.dll')
        sources.extend((candidate.__file__, native.__file__))
    else:
        trial, new_src = make_trial(src.decode(), args.dll)
        dll_path = args.dll
    keep = [{k: ns[k] for k in ('_ONLINE_THRESHOLD_BYTES', '_KEY_BLOCK', '_SCORE_WORKSPACE_BYTES')}
            for ns in (reference, trial)]
    warmups = 4
    state = [int(x) for x in np.random.SeedSequence(args.seed).generate_state(warmups + args.repeats + 1)]
    fns = {'baseline': (reference['sdpa'], {}), 'candidate': (trial['sdpa'], {})}
    report = {'experiment': 'streaming-additive-mask-AVX2', 'utc_started': datetime.now(timezone.utc).isoformat(),
              'reference_commit': ref, 'reference_sha256': sha256(src).hexdigest(),
              'trial_candidate_sha256': sha256(new_src.encode()).hexdigest(), 'hardware': hw,
              'numpy': np.__version__, 'openblas_threads': 1, 'seed': args.seed, 'warmups': warmups,
              'repeats': args.repeats, 'integrated': args.integrated, 'native_dll_sha256': digest(dll_path),
              'sleef_dll_sha256': digest(Path(_sleef_exp.__file__).with_suffix('.dll')),
              'sources_sha256': {Path(f).relative_to(TASK).as_posix(): digest(f) for f in sources},
              'speedup_definition': 'same-run 4e2859d median / streaming validation median',
              'scope': 'online FP32/64 row-wise additive masks; separate AVX2 validation for skipped causal keys; unchanged dense path',
              'cases': []}
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        report['edge_checks'] = check_edges(reference, trial, keep)
        if args.integrated:
            report['integrated_checks'] = check_integrated(reference['sdpa'], native)
        report['small_checks'] = {n: bench.check_small_inputs(np, f) for n, (f, _) in fns.items()}
        generate = bench.generate_mask
        for name in dict.fromkeys(args.case or CASES):
            shape, kind, causal, dtype = CASES[name]
            mask = generate(np, *shape[2:4], kind, state[-1])
            if mask is not None:
                mask = mask.astype(dtype, copy=False)
            with patch.object(bench, 'generate_mask', return_value=mask):
                data = bench.run_case(np, (name, shape, kind, causal, 0), fns, state[:-1], state[-1], warmups)
            b, h, lq, lk, _, _ = shape
            kept = min(lq, lk) if causal else lk
            online = 8 * b * h * lq * kept >= candidate._ONLINE_THRESHOLD_BYTES
            streamed = online and mask is not None and supported(mask, lq, lk)
            data.update(streamed=streamed, mask_dtype=None if mask is None else str(mask.dtype),
                        wins=sum(t['latency_ns']['candidate'] < t['latency_ns']['baseline'] for t in data['trials']))
            report['cases'].append(data)
            m = data['median_ns']
            print(f'{name:32} {m["baseline"]/1e6:8.3f} -> {m["candidate"]/1e6:8.3f} ms '
                  f'{data["speedup"]:.3f}x ({data["wins"]}/{args.repeats}) streamed={streamed}', flush=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
