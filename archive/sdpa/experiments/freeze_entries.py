"""Benchmark current public defaults against v00 on CPU0-19. Pass a new JSON path."""
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / '1'
sys.path.insert(0, str(SRC))
import bench_sdpa as bench


def manifest():
    files = [p for p in SRC.rglob('*') if p.is_file() and p.suffix in
             ('.cmd', '.py', '.dll', '.cpp', '.inc', '.hpp', '.toml', '.lock')]
    files.append(Path(__file__).resolve())
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}


def main():
    out = Path(sys.argv[1])
    partial = out.with_suffix('.partial.json')
    if partial.exists() or out.exists():
        raise FileExistsError(out)
    if not ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(-1), (1 << 20) - 1):
        raise ctypes.WinError()
    for key in bench.THREAD_VARS:
        os.environ[key] = '20'
    for key in ('PE_LAYOUT', 'PE_QUERY_PANEL', 'PE_MASK_PARALLEL', 'PE_TILE_SHAPE'):
        os.environ.pop(key, None)
    import numpy as np
    import candidate, baseline
    hw = bench.hardware_metadata()
    assert hw['cpu_affinity'] == list(range(20)) and bench.openblas_thread_limit(np) == 20
    data = dict(start=datetime.now(timezone.utc).isoformat(), sha256=manifest(), hardware=hw,
                blas_threads=20, python=sys.version, numpy=np.__version__, checks={}, cases=[])

    def select(name):
        if name == 'cv':
            os.environ['SDPA_KERNEL'] = 'qk12_pe_cv'
        else:
            os.environ.pop('SDPA_KERNEL', None)
        return baseline.sdpa if name == 'v00' else candidate.sdpa

    for mode in ('v00', 'direct', 'cv'):
        data['checks'][mode] = bench.check_small_inputs(np, select(mode))
    cases = [*bench.CASES,
             ('periodic_causal', (1,1,2048,2048,64,64), 'boolean', True, 0),
             ('decode', (1,1,1,65536,64,64), 'none', False, 0),
             ('heads_4x8', (8,32,4,8,64,64), 'none', False, 0),
             ('wide_d', (1,1,8192,8192,8192,16), 'none', False, 0)]
    from itertools import permutations
    from time import perf_counter_ns
    from statistics import median
    orders = list(permutations(('v00','direct','cv')))
    for i, case in enumerate(cases):
        name, shape, kind, causal, zeros = case
        seed = 71300 + i
        if bench.available_memory() < bench.memory_estimate(case) + 2 * 2**30:
            raise MemoryError(name)
        arrays = bench.generate_inputs(np, seed, shape, zeros)
        mask = bench.generate_mask(np, *shape[2:4], kind, seed)
        inputs = arrays if mask is None else (*arrays, mask)
        def digests():
            return [hashlib.sha256(a).hexdigest() for a in inputs]
        initial = digests()
        allowed = bench.allowed_positions(np, shape, mask, causal)
        empty = np.flatnonzero(~allowed.any(axis=1))
        ref = bench.performance_reference(np, *arrays, mask, allowed)
        del allowed
        opts = dict(attn_mask=mask, is_causal=causal)
        trials, errors = [], {}
        for j, order in enumerate([orders[0], *orders]):
            ns = {}
            for mode in order:
                fn = select(mode)
                t = perf_counter_ns()
                result = fn(*arrays, **opts)
                ns[mode] = perf_counter_ns() - t
                bench.check_output(np, result, ref, empty)
                errors[mode] = max(errors.get(mode, 0), float(np.max(np.abs(result-ref))))
            if j:
                trials.append(dict(order=order, ns=ns))
        assert initial == digests(), f'input mutation: {name}'
        ms = {m: median(t['ns'][m] for t in trials)/1e6 for m in orders[0]}
        data['cases'].append(dict(name=name, shape=shape, mask=kind, causal=causal, zero_fraction=zeros,
                                  seed=seed, input_sha256=initial, max_abs=errors, trials=trials, median_ms=ms))
        partial.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf8')
        print(name, ms, flush=True)
        del arrays, inputs, mask, ref
    assert manifest() == data['sha256']
    data['finished'] = datetime.now(timezone.utc).isoformat()
    data['complete'] = True
    partial.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf8')
    partial.rename(out)


if __name__ == '__main__':
    main()
