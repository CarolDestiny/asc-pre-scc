"""Evaluate shared boolean key pruning against the retained candidate."""

import argparse
import ctypes
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import warnings
from unittest.mock import patch

from bench_online_softmax import TASK, bench, np
import candidate

REFERENCE = "11acf83"
LOW_RATES = (10, 25, 50)
LOW_RATE_GROUPS = ("small", "wide", "multihead", "long")
SWEEP_REFERENCE_GATE = 75
SWEEP_TRIAL_GATE = 10
SHAPES = {
    "wide": ((1, 1, 256, 8192, 64, 64), (None, 0, 1, 50, 75, 90, 99, 100)),
    "multihead": ((1, 4, 1024, 1024, 64, 64), (None, 0, 1, 90)),
    "small": ((1, 1, 64, 1024, 64, 64), (0, 1, 75, 90)),
    "few_queries": ((1, 1, 16, 8192, 64, 64), (90,)),
    "long": ((1, 1, 1024, 8192, 64, 64), (75,)),
}


def check_pruning(previous):
    q, k, v = bench.generate_inputs(np, 190, (2, 2, 64, 1024, 5, 3), stride=2)
    q, k, v = q[::-1], k[..., ::-1, :], v[..., ::-1, :]
    base = np.zeros(2 * k.shape[-2], dtype=bool)[::-2]
    base[::9] = True
    share = np.broadcast_to(base, (*q.shape[:-1], k.shape[-2]))
    per_head = np.broadcast_to(base, (1, 2, 1, len(base))).copy()
    per_head[:, 1, :, 1::9] = True
    per_query = np.broadcast_to(base, (q.shape[-2], len(base))).copy()
    per_query[::2, 1::9] = True
    none_visible = np.zeros_like(base)
    min_blocked = (len(base) * candidate._KEY_PRUNE_MIN_BLOCKED_PERCENT + 99) // 100
    threshold = np.arange(len(base)) >= min_blocked
    below_threshold = np.arange(len(base)) >= min_blocked - 1
    checks = 0
    for mask, causal, count_calls, index_calls in (
        (base, False, 1, 1), (share, False, 1, 1), (base[None, None, None], False, 1, 1),
        (per_head, False, 0, 0), (per_query, False, 0, 0), (base, True, 0, 0),
        (threshold, False, 1, 1), (below_threshold, False, 1, 0),
        (np.ones_like(base), False, 1, 0), (none_visible, False, 1, 0),
        (np.where(base, 0.0, -np.inf), False, 0, 0), (None, False, 0, 0),
    ):
        inputs = (q, k, v, mask) if mask is not None else (q, k, v)
        saved = tuple(array.copy() for array in inputs)
        kwargs = {"attn_mask": mask, "is_causal": causal, "scale": -0.1}
        expected = previous(q, k, v, **kwargs)
        for selected in (1 << 60, 0):
            with patch.object(candidate, "_ONLINE_THRESHOLD_BYTES", selected), patch.object(
                np, "count_nonzero", wraps=np.count_nonzero
            ) as count, patch.object(np, "flatnonzero", wraps=np.flatnonzero) as indices:
                actual = candidate.sdpa(q, k, v, **kwargs)
                assert count.call_count == count_calls and indices.call_count == index_calls
            allowed = np.ones((*q.shape[:-1], k.shape[-2]), dtype=bool)
            if mask is not None:
                allowed &= mask if mask.dtype == bool else np.isfinite(mask)
            if causal:
                allowed &= np.arange(k.shape[-2])[None, :] <= np.arange(q.shape[-2])[:, None]
            bench.check_output(np, actual, expected, ())
            np.testing.assert_array_equal(actual[~allowed.any(axis=-1)], 0)
            checks += 1
        for actual, original in zip(inputs, saved):
            np.testing.assert_array_equal(actual, original)

    for invalid in (np.zeros((2, 2, 2, 2, 1024), bool),
                    np.broadcast_to(none_visible, (3, 1, 1, 1024)),
                    np.zeros(1023, bool)):
        for fn in (previous, candidate.sdpa):
            try:
                fn(q, k, v, attn_mask=invalid)
            except ValueError:
                checks += 1
            else:
                raise AssertionError("invalid mask bypassed the shape check")
    with patch.object(np, "count_nonzero", side_effect=AssertionError("small Q cannot count keys")):
        bench.check_output(np, candidate.sdpa(q[..., :16, :], k, v, attn_mask=base),
                           previous(q[..., :16, :], k, v, attn_mask=base), ())
    return checks + 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=SHAPES, action="append")
    parser.add_argument("--sweep-low-rates", action="store_true", help="reproduce the original 75 versus 10 percent gate comparison")
    parser.add_argument("--blocked-percent", action="append", type=int, choices=range(101),
                        metavar="0..100", help="override the tested percentages; repeatable")
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.sweep_low_rates and any(not SWEEP_TRIAL_GATE <= p < SWEEP_REFERENCE_GATE for p in args.blocked_percent or ()):
        parser.error("--sweep-low-rates requires percentages from 10 to 74")
    if args.repeats < 4 or args.repeats % 2 or args.seed < 0 or args.output.exists():
        parser.error("use an even repeat count >= 4, a nonnegative seed, and a new output path")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), 1 << 2):
        raise ctypes.WinError(ctypes.get_last_error())
    host = bench.hardware_metadata()
    if host.get("cpu_affinity") != [2] or bench.openblas_thread_limit(np) != 1:
        raise RuntimeError("expected CPU 2 and one OpenBLAS thread")
    ref = subprocess.check_output(["git", "rev-parse", REFERENCE], text=True, cwd=TASK.parent).strip()
    source = subprocess.check_output(["git", "show", f"{ref}:1/candidate.py"], cwd=TASK.parent)
    namespace = {}
    exec(compile(source, "retained/candidate.py", "exec"), namespace)
    previous = namespace["sdpa"]
    implementations = {"baseline": (previous, {}), "candidate": (candidate.sdpa, {})}
    active_gate = candidate._KEY_PRUNE_MIN_BLOCKED_PERCENT
    if args.sweep_low_rates:
        if args.group and not set(args.group) <= set(LOW_RATE_GROUPS):
            parser.error("--sweep-low-rates requires groups that pass the size guard")
        code = compile(Path(candidate.__file__).read_bytes(), "candidate_gate_trial.py", "exec")
        implementations = {}
        for name, gate in (("baseline", SWEEP_REFERENCE_GATE), ("candidate", SWEEP_TRIAL_GATE)):
            trial = {}
            exec(code, trial)
            trial["_KEY_PRUNE_MIN_BLOCKED_PERCENT"] = gate
            implementations[name] = (trial["sdpa"], {})
        active_gate = SWEEP_TRIAL_GATE
    warmups = 2
    seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(args.seed).spawn(warmups + args.repeats)]
    report = {
        "mode": "full-sdpa-shared-key-pruning-vs-retained", "utc_started": datetime.now(timezone.utc).isoformat(),
        "hardware": host, "numpy": np.__version__, "blas_threads": 1,
        "reference_commit": ref, "reference_sha256": sha256(source).hexdigest(),
        "source_hashes": {Path(p).relative_to(TASK).as_posix(): sha256(Path(p).read_bytes()).hexdigest()
                          for p in (__file__, candidate.__file__, bench.__file__, TASK / "experiments/bench_online_softmax.py")},
        "speedup_definition": "same-run retained median / shared-key-pruning median",
        "scope": "full call from float32 inputs and shared 1D boolean mask, including count, index and gathers",
        "warmups": warmups, "repeats": args.repeats, "seed": args.seed, "cases": [],
        "candidate_gate_percent": active_gate,
    }
    if args.sweep_low_rates:
        del report["reference_commit"], report["reference_sha256"]
        report.update(mode="full-sdpa-shared-key-pruning-low-rate-sweep", source_base_commit=ref,
                      reference_gate_percent=SWEEP_REFERENCE_GATE, trial_gate_percent=SWEEP_TRIAL_GATE,
                      speedup_definition="same-run 75-percent gate median / 10-percent gate median")
    gather_checks = 0
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        report["small_checks"] = [bench.check_small_inputs(np, fn) for fn, _ in implementations.values()]
        report["pruning_edge_checks"] = check_pruning(previous)
        groups = args.group or (LOW_RATE_GROUPS if args.sweep_low_rates else SHAPES)
        for group in dict.fromkeys(groups):
            shape, rates = SHAPES[group]
            if args.blocked_percent or args.sweep_low_rates:
                rates = tuple(dict.fromkeys(args.blocked_percent or LOW_RATES))
            b, h, lq, lk, _, _ = shape
            mask_seed = int(np.random.SeedSequence([args.seed, lk]).generate_state(1)[0])
            permutation = np.random.default_rng(mask_seed).permutation(lk)
            for rate in rates:
                n_blocked = 0 if rate is None else (lk * rate + 99) // 100
                mask = None if rate is None else np.ones(lk, dtype=bool)
                if mask is not None:
                    mask[permutation[:n_blocked]] = False
                eligible = mask is not None and lq >= 64 and lk >= 256 and lq * lk >= 65536
                compact = eligible and 100 * n_blocked >= active_gate * lk
                inputs = bench.generate_inputs(np, seeds[0], (*shape[:4], 1, 1))
                for side, expected_gathers in (("baseline", 0), ("candidate", int(compact and n_blocked < lk))):
                    fn = implementations[side][0]
                    with patch.object(np, "flatnonzero", wraps=np.flatnonzero) as gather:
                        fn(*inputs, attn_mask=mask)
                    assert gather.call_count == expected_gathers
                gather_checks += 2
                name = f"{group}_{'unmasked' if rate is None else rate}"
                case = (name, shape, "none" if mask is None else "boolean", False, 0)
                # Override only fixture generation; the shared reference, checks,
                # and timings still see the original, uncompressed K and V.
                with patch.object(bench, "generate_mask", return_value=mask):
                    data = bench.run_case(np, case, implementations, seeds, mask_seed, warmups)
                kept = lk - n_blocked if compact else lk
                data.update(mask_seed=mask_seed, nominal_blocked_percent=rate, blocked_keys=n_blocked,
                            keys_computed=kept, planned_score_positions={"reference": b*h*lq*lk, "candidate": b*h*lq*kept},
                            candidate_path="zero" if kept == 0 else "compact" if compact else "fallback_counted" if eligible else "unchanged",
                            wins=sum(t["latency_ns"]["candidate"] < t["latency_ns"]["baseline"] for t in data["trials"]))
                report["cases"].append(data)
                t = data["median_ns"]
                print(f"{name:20} {data['candidate_path']:17} {t['baseline']/1e6:8.3f} -> {t['candidate']/1e6:8.3f} ms "
                      f"{data['speedup']:.3f}x ({data['wins']}/{args.repeats})", flush=True)
    report["untimed_gather_dispatch_checks"] = gather_checks
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
