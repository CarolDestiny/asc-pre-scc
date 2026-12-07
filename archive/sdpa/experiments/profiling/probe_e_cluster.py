"""Measure the existing query-split kernel on CPU 2 and the E cluster at CPUs 8..11."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
from statistics import median
import tempfile

from _paths import PROFILING, ROOT
from probe_pe_efficiency import SOURCES, build, child, recv

E_CPUS = (8, 9, 10, 11)
SINGLES = tuple(f'E{cpu}' for cpu in E_CPUS)
MODES = {'P2': [2], **{name: [cpu] for name, cpu in zip(SINGLES, E_CPUS)}, '4E': list(E_CPUS)}
SHAPE = (1, 1, 2048, 2048, 64, 64)
FIRST_SEED = 291000


def sha(data):
    return hashlib.sha256(data).hexdigest()


def orders():
    # Six-treatment Williams design balances positions and ordered adjacent pairs per block.
    rng = random.Random(291)
    for _ in range(6):  # First block warms every mode in every position.
        labels = list(MODES)
        rng.shuffle(labels)
        shifts = list(range(6))
        rng.shuffle(shifts)
        for shift in shifts:
            yield [labels[(i + shift) % 6] for i in (0, 1, 5, 2, 4, 3)]


def close_child(conn, proc):
    try:
        conn.send(None)
    except OSError:
        pass
    conn.close()
    proc.join(5)
    if proc.is_alive():
        proc.terminate()
        proc.join()


def durations(measurement):
    submit, returned, *workers = measurement['stages'][2]
    longest = max(end - start for start, end in zip(workers[::2], workers[1::2]))
    hz = measurement['hz']
    return {'full_call': measurement['ns'] / 1e6, 'compute_stage': (returned - submit) * 1000 / hz,
            'longest_compute_worker_body': longest * 1000 / hz}


def summarize(rows):
    durations_ms = {mode: [durations(r['measurements'][mode]) for r in rows] for mode in MODES}
    summary = {}
    for scope in durations_ms['P2'][0]:
        times = {mode: median(v[scope] for v in values) for mode, values in durations_ms.items()}
        four = times['4E']
        single_rates = [1 / times[mode] for mode in SINGLES]
        per_core_speedup = {mode: times[mode] / four for mode in SINGLES}
        summary[scope] = dict(median_ms=times, speedup_4E_over_each_1E=per_core_speedup,
                              efficiency_4E_over_each_1E={k: v / 4 for k, v in per_core_speedup.items()},
                              speedup_over_harmonic_mean_1E=4 / (four * sum(single_rates)),
                              efficiency_vs_sum_of_single_rates=1 / (four * sum(single_rates)),
                              equivalent_P_cores=times['P2'] / four)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/pe-e4-cluster.json')
    output = parser.parse_args().output
    if output.exists():
        parser.error('choose a new output file')
    os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', SDPA_KERNEL='qk12_pe', PE_LAYOUT='interleaved')
    import numpy as np
    import bench_sdpa as bench
    from bench_pe import Affinity

    affinity = Affinity()
    allowed_mask = affinity.masks()[0] & ((1 << 20) - 1)
    required = sum(1 << cpu for cpu in (2, *E_CPUS))
    if (allowed_mask & required) != required or not affinity.process(-1, allowed_mask):
        raise RuntimeError('required CPUs unavailable inside CPUs 0..19')
    probes = (Path(__file__).name, 'probe_pe_efficiency.py', 'probe_pe_slots.py', 'probe_pe_broadcast.py')
    inputs = [(PROFILING / name).relative_to(ROOT).as_posix() for name in probes]
    inputs.extend(('bench_pe.py', 'bench_sdpa.py', 'candidate.py', 'controls/pe_pool_cv.hpp', 'fused_pe.dll'))
    inputs.extend(name for name in SOURCES if name != 'pe_pool.hpp')
    hashes = {name: sha((ROOT / name).read_bytes()) for name in inputs}
    rows, topology, clients = [], {}, {}
    with tempfile.TemporaryDirectory(prefix='pe_e_cluster_') as folder, ExitStack() as stack:
        dll = build(Path(folder))
        compiled = {p.name: sha(p.read_bytes()) for p in (dll, *(dll.parent / n for n in SOURCES))}
        for name, cpus in MODES.items():
            conn, remote = mp.Pipe()
            proc = mp.Process(target=child, args=(remote, dll, cpus, False))
            proc.start()
            remote.close()
            stack.callback(close_child, conn, proc)
            clients[name] = conn
            flat = recv(conn)
            topology[name] = [flat[i:i + 4] for i in range(0, len(flat), 4)]
            expected = [[cpu, 0, lane, int(cpu in E_CPUS)] for lane, cpu in enumerate(cpus)]
            if topology[name] != expected:
                raise RuntimeError(f'{name}: unexpected CPU/unit/lane/E topology {topology[name]}')
        print('Verified topology:', topology, flush=True)
        mask = bench.generate_mask(np, 2048, 2048, 'boolean', 42)
        allowed = bench.allowed_positions(np, SHAPE, mask, True)
        for i, order in enumerate(orders()):
            seed = FIRST_SEED + i
            arrays = bench.generate_inputs(np, seed, SHAPE)
            ref = bench.performance_reference(np, *arrays, mask, allowed)
            measurements = {}
            output_hash = None
            for name in order:
                clients[name].send((seed, 1, 0))  # one compute pass, fresh packing allocations
                sample = recv(clients[name])
                result = sample.pop('output')
                bench.check_output(np, result, ref, [0])
                digest = sha(result)
                if output_hash is not None and digest != output_hash:
                    raise AssertionError(f'output differs across modes for seed {seed}')
                output_hash = digest
                measurements[name] = sample
            if i >= 6:
                rows.append(dict(seed=seed, order=order, qkv_sha256=[sha(a) for a in arrays],
                                 output_sha256=output_hash, measurements=measurements))
    if any(sha((ROOT / name).read_bytes()) != value for name, value in hashes.items()):
        raise RuntimeError('benchmark inputs changed during measurement')
    report = dict(shape=SHAPE, mask='period-3 boolean, first row empty, causal', mask_sha256=sha(mask),
                  kernel='qk12_pe, CV pool, interleaved query split, one pass, fresh pack allocations',
                  warmup_rounds=6, warmup_first_seed=FIRST_SEED, measured_rounds=len(rows),
                  order_design='Randomized six-mode Williams blocks; each client called synchronously',
                  topology_fields=['cpu', 'unit', 'lane', 'is_E'], topology=topology,
                  parent_process_mask=hex(allowed_mask), stage_order=['validate', 'pack', 'compute'],
                  units='ns is full sdpa wall time; stages are QPC ticks [submit, return, per-worker start/end pairs]; hz is ticks/s',
                  summary_method='Ratios of median times; body is longest individual compute callback duration per call',
                  validation='Independent FP64 per seed, atol=1e-4 rtol=1e-3; exact zero row, equal bits across modes',
                  source_sha256=hashes, instrumented_build_sha256=compiled, rounds=rows, summary=summarize(rows))
    text = json.dumps(report, separators=(',', ':'), allow_nan=False)
    with output.open('x', encoding='utf8') as f:
        f.write(text + '\n')
    print(json.dumps(report['summary'], indent=2))


if __name__ == '__main__':
    main()
