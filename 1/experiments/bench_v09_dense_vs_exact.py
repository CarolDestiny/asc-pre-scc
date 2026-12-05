"""Pair v09 exact causal SDPA with dense v09 feeding the identical native consumer."""

import argparse
import ctypes as C
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch
import warnings

from bench_v09_causal_exact import CASES, Trace, V09_COMMIT, V09_SOURCE, native_trial
from bench_hotspots import TASK, bench, candidate, np, pin_cpu
import baseline
import _streaming_mask


def dense_control(source):
    """Generate an experiment-only control, retaining exactly the consumer body."""
    start = source.index('extern "C" __declspec(dllexport) int v09_exact_head(')
    body = source[start:].replace('v09_exact_head(', 'v09_dense_head(', 1)
    body = body.replace('Buf packed_q((qb + 5) / 6 * 6 * 64), packed_k((kb + 7) / 8 * 8 * 64);',
                        'Buf packed_q((lq + 5) / 6 * 6 * 64), packed_k((lk + 7) / 8 * 8 * 64);')
    body = body.replace('Buf scores(qb * kb)', 'Buf scores(lq * lk)')
    body = body.replace('    for (I qi = 0; qi < lq; qi += qb) {', '''    pack<6>(query, lq, packed_q.x);
    pack<8>(key, lk, packed_k.x);
    if (qk64_w2(packed_q.x, packed_k.x, scores.x, lq, lk)) return 1;
    for (I qi = 0; qi < lq; qi += qb) {''', 1)
    lo = body.index('            const I first =')
    hi = body.index('            for (I row = first; row < qj; ++row)', lo)
    body = body[:lo] + '''            const I first = std::max(qi, ki);
            auto t = trace ? ns() : 0;
''' + body[hi:]
    body = body.replace('scores.x + (row - first) * cols', 'scores.x + row * lk + ki')
    lo = body.index('                if (trace && row < full) {')
    hi = body.index('\n            }', lo)
    body = body[:lo] + body[hi:]
    assert body.count('scores.x + row * lk + ki') == 2
    assert body.count('qk64_w2(') == 1 and 'causal_row_qk(' not in body
    return source + '\n' + body


def dense_trial(source, kernel):
    # Keep original K/V for the full v09 call. The shared downstream still
    # reads only the same causal prefixes as the exact implementation.
    crop = '    if kept_keys < lk:\n'
    dispatch, dense = source.split('    # Keep float64 scores', 1)
    assert dispatch.count(crop) == 1
    dispatch = dispatch.replace(crop, '    if kept_keys < lk and not is_causal:\n', 1)
    ns = native_trial(dispatch + '    # Keep float64 scores' + dense, kernel, True)
    ns['_online_block_sizes'] = lambda b, h, lq, lk, causal: candidate._online_block_sizes(
        b, h, lq, min(lq, lk) if causal else lk, causal)
    return ns['sdpa']


def bind(library, name):
    fn = getattr(library, name)
    fn.argtypes = (C.c_void_p,) * 5 + (C.c_ssize_t,) * 8 + (C.c_int, C.POINTER(Trace))
    fn.restype = C.c_int
    return fn


def run(library, source, report):
    exact = native_trial(source, bind(library, 'v09_exact_head'), True)['sdpa']
    dense = dense_trial(source, bind(library, 'v09_dense_head'))
    implementations = {'v0': baseline.sdpa, 'ac1b499': candidate.sdpa, 'dense_v09': dense}
    warmups, repeats = report['warmups'], report['repeats']
    for case, rng in zip(CASES, np.random.SeedSequence(report['root_seed']).spawn(len(CASES))):
        name, shape, kind, causal, zeros = case
        seeds = [int(s) for s in rng.generate_state(warmups + repeats + 1)]
        arrays = bench.generate_inputs(np, seeds[0], shape, zeros)
        mask = bench.generate_mask(np, *shape[2:4], kind, seeds[-1])
        with patch.object(np, 'matmul', side_effect=AssertionError('native variant used NumPy matmul')):
            for fn in (dense, exact):
                fn(*arrays, attn_mask=mask, is_causal=causal)
        b, h, lq, lk, _, _ = shape
        exact_positions = b * h * sum(min(i + 1, lk) for i in range(lq))
        for label, fn in implementations.items():
            pair = {'baseline': (fn, {}), 'candidate': (exact, {})}
            result = bench.run_case(np, case, pair, seeds[:-1], seeds[-1], warmups)
            result.update(comparator=label, exact_qk_positions=exact_positions,
                          dense_v09_qk_positions=b * h * lq * lk)
            report['runs'].append(result)
            times = result['median_ns']
            wins = sum(t['latency_ns']['candidate'] < t['latency_ns']['baseline'] for t in result['trials'])
            print(f'{name:26} {label:10} {times["baseline"]/1e6:7.3f} -> {times["candidate"]/1e6:7.3f} ms '
                  f'{result["speedup"]:.3f}x ({wins}/{repeats})', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sleef-include', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('use a new output path')
    pin_cpu(2)
    hardware = bench.hardware_metadata()
    features = np._core._multiarray_umath.__cpu_features__
    if (hardware.get('cpu_affinity') != [2] or bench.openblas_thread_limit(np) != 1
            or not (features.get('AVX2') and features.get('FMA3'))
            or _streaming_mask._ADD is None or _streaming_mask._CHECK is None
            or candidate.score_exp.__globals__['_KERNEL'] is None):
        raise RuntimeError('requires CPU 2, one OpenBLAS thread, AVX2/FMA and both retained DLLs')

    def from_git(ref, file):
        return subprocess.check_output(['git', 'show', f'{ref}:1/{file}'], cwd=TASK)

    baseline_path, candidate_path = Path(baseline.__file__), Path(candidate.__file__)
    for path, ref in ((baseline_path, '3ceeee2'), (candidate_path, 'ac1b499')):
        if path.read_bytes().replace(b'\r\n', b'\n') != from_git(ref, path.name).replace(b'\r\n', b'\n'):
            raise RuntimeError(f'{path.name} differs from {ref}')
    v09 = from_git(V09_COMMIT, V09_SOURCE.removeprefix('1/'))
    cpp = Path(__file__).with_name('v09_causal_exact.cpp')
    combined = dense_control(cpp.read_text(encoding='utf-8'))
    header = args.sleef_include.resolve() / 'sleefinline_avx2.h'
    compiler = str(Path(shutil.which('clang++')).resolve())
    flags = ['-std=c++17', '-O3', '-mavx2', '-mfma', '-ffp-contract=off', '-shared']
    dependencies = (Path(__file__), cpp, baseline_path, candidate_path, Path(bench.__file__),
                    Path(_streaming_mask.__file__).with_suffix('.dll'), TASK / '_sleef_exp.dll',
                    Path(__file__).with_name('bench_v09_causal_exact.py'))
    report = {'experiment': 'same-run-v09-exact-vs-dense-and-v0', 'retained_commit': 'ac1b499',
              'baseline_commit': '3ceeee2', 'v09_commit': V09_COMMIT, 'hardware': hardware,
              'numpy': np.__version__, 'openblas_threads': 1, 'warmups': 2, 'repeats': 8, 'root_seed': 20261211,
              'compiler': subprocess.check_output([compiler, '--version'], text=True).splitlines()[0],
              'flags': flags, 'v09_source_sha256': sha256(v09).hexdigest(),
              'sleef_header_sha256': sha256(header.read_bytes()).hexdigest(),
              'combined_source_sha256': sha256(combined.encode()).hexdigest(),
              'sha256': {f.relative_to(TASK).as_posix(): sha256(f.read_bytes()).hexdigest() for f in dependencies},
              'dense_control': 'one archived v09 QK per head over original Lq x Lk; same online causal mask, Softmax and PV consumer',
              'runs': []}
    with TemporaryDirectory(prefix='v09-dense-vs-exact-') as temp:
        folder = Path(temp)
        (folder / 'qk64_w2.cpp').write_bytes(v09)
        source = folder / 'combined.cpp'
        source.write_bytes(combined.encode())
        dll = folder / 'v09_comparison.dll'
        subprocess.run([compiler, *flags, '-I', str(header.parent), str(source), '-o', str(dll)], check=True)
        report['dll_sha256'] = sha256(dll.read_bytes()).hexdigest()
        with os.add_dll_directory(str(Path(compiler).parent)):
            library = C.CDLL(str(dll))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error', RuntimeWarning)
                run(library, candidate_path.read_text(encoding='utf-8'), report)
        finally:
            C.windll.kernel32.FreeLibrary.argtypes = (C.c_void_p,)
            C.windll.kernel32.FreeLibrary(library._handle)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
