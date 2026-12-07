"""Time stages of the retained SDPA source without editing candidate.py."""

import argparse
import ast
import ctypes
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter_ns
import warnings

TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK))
import bench_sdpa as bench

for variable in bench.THREAD_VARS:
    os.environ[variable] = "1"
import numpy as np
import candidate

# The SLEEF revision adds one import and replaces one exp call in place.
# Refuse to attribute timings to any other candidate body.
SOURCE_LINE_OFFSETS = {
    "b99a3f36aec210ad1ab1bacc8689a73eb104842a3507aa7eb30897f559b6810b": 0,
    "32ad995efa72b0b337396e396aff03d3ef58b25d2de8076e84797923efd1bc19": 1,
}
RANGES = {
    "sdpa": (
        (124, 137, "input_check"), (138, 145, "setup"), (148, 163, "key_compaction"),
        (168, 168, "mask_check"), (170, 170, "mask_apply"),
        (175, 175, "score_scale"), (177, 177, "mask_check"), (178, 192, "mask_apply"),
        (193, 195, "softmax_stats"), (196, 196, "exp"), (197, 197, "softmax_stats"),
        (199, 199, "finish"), (201, 201, "pv"), (202, 203, "finish"),
    ),
    "_online_sdpa": (
        (43, 44, "setup"), (45, 47, "prepare_fp64"), (48, 56, "setup"),
        (59, 64, "setup"), (66, 67, "setup"), (68, 68, "qk"), (69, 83, "mask_apply"),
        (85, 91, "softmax_stats"), (92, 92, "exp"), (93, 95, "softmax_stats"),
        (96, 96, "exp"), (97, 98, "softmax_stats"), (99, 100, "online_merge"),
        (101, 101, "pv"), (102, 102, "online_merge"), (104, 104, "softmax_stats"),
        (105, 105, "pv"), (106, 106, "softmax_stats"), (108, 110, "finish"),
    ),
}
STREAM_SOURCE = "8eee40819241669446756274689f3160cdf41c76afa5ce0e2c72e3033b789c43"
STREAM_RANGES = {
    "sdpa": (
        (131, 144, "input_check"), (145, 152, "setup"), (155, 170, "key_compaction"),
        (173, 176, "setup"), (179, 179, "mask_apply"), (181, 181, "mask_check"), (182, 182, "mask_apply"),
        (187, 187, "score_scale"), (189, 189, "mask_check"), (190, 204, "mask_apply"),
        (205, 207, "softmax_stats"), (208, 208, "exp"), (209, 209, "softmax_stats"),
        (211, 211, "finish"), (213, 213, "pv"), (214, 215, "finish"),
    ),
    "_online_sdpa": (
        (45, 46, "setup"), (47, 49, "prepare_fp64"), (50, 58, "setup"),
        (61, 66, "setup"), (68, 69, "setup"), (70, 70, "qk"),
        (71, 81, "mask_apply"), (82, 82, "mask_stream"), (83, 87, "mask_apply"),
        (89, 95, "softmax_stats"), (96, 96, "exp"), (97, 99, "softmax_stats"),
        (100, 100, "exp"), (101, 102, "softmax_stats"), (103, 104, "online_merge"),
        (105, 105, "pv"), (106, 106, "online_merge"), (108, 108, "softmax_stats"),
        (109, 109, "pv"), (110, 110, "softmax_stats"), (112, 114, "mask_check"), (115, 117, "finish"),
    ),
}
STAGES = tuple(sorted({name for mapping in (RANGES, STREAM_RANGES) for ranges in mapping.values() for _, _, name in ranges} |
                      {"qk", "prepare_fp64", "other"}))
STAGE_INDEX = {name: i for i, name in enumerate(STAGES)}
CONTROL = {case[0]: case[1:] for case in bench.CASES}
SQUARE = (1, 1, 2048, 2048, 64, 64)
CASES = {
    "shape_short64": CONTROL["shape_short64"],
    "mask_none": CONTROL["mask_none"],
    "mask_additive": CONTROL["mask_additive"],
    "large_square1024": CONTROL["large_square1024"],
    "square2048": (SQUARE, "none", False, 0),
    "square2048_additive": (SQUARE, "additive", False, 0),
    "square2048_additive_causal": (SQUARE, "additive", True, 0),
    "square2048_boolean_causal": (SQUARE, "boolean", True, 0),
    "square2048_shared25": (SQUARE, "shared25", False, 0),
    "shortq_longk128": ((1, 1, 256, 8192, 128, 64), "none", False, 0),
    "square2048_heads8": ((1, 8, 2048, 2048, 64, 64), "none", False, 0),
}


def wrap(block, stage):
    start = ast.parse("_hs_start = _hs_clock()").body[0]
    end = ast.parse(f"_hs_totals[{STAGE_INDEX[stage]}] += _hs_clock() - _hs_start").body[0]
    # Preserve accounting even for the fully masked early exit and dense return.
    if any(isinstance(part, ast.Return) for node in block for part in ast.walk(node)):
        return [start, ast.Try(body=block, handlers=[], orelse=[], finalbody=[end])]
    return [start, *block, end]


def instrument_body(body, ranges, offset, dense_qk=None):
    result, pending, pending_stage = [], [], None
    for node in body:
        stage = next((name for lo, hi, name in ranges
                      if lo + offset <= node.lineno and node.end_lineno <= hi + offset), None)
        if stage is not None and stage == pending_stage:
            pending.append(node)
            continue
        if pending:
            result.extend(wrap(pending, pending_stage))
        pending, pending_stage = [], stage
        if stage is not None:
            pending.append(node)
        elif node.lineno == dense_qk:
            left = ast.parse("_hs_query = q.astype(np.float64)\n_hs_key_t = np.swapaxes(k.astype(np.float64), -1, -2)").body
            right = ast.parse("scores = np.matmul(_hs_query, _hs_key_t)\ndel _hs_query, _hs_key_t").body
            result.extend(wrap(left, "prepare_fp64"))
            result.extend(wrap(right, "qk"))
        else:
            for field in ("body", "orelse"):
                nested = getattr(node, field, None)
                if nested:
                    setattr(node, field, instrument_body(nested, ranges, offset, dense_qk))
            result.append(node)
    if pending:
        result.extend(wrap(pending, pending_stage))
    return result


def load_instrumented(source):
    source = source.replace(b"\r\n", b"\n")
    digest = sha256(source).hexdigest()
    if digest == STREAM_SOURCE:
        ranges, offset, dense_qk = STREAM_RANGES, 0, 186
    else:
        offset = SOURCE_LINE_OFFSETS.get(digest)
        if offset is None:
            raise RuntimeError("source changed: verify the stage ranges before using this diagnostic")
        ranges, dense_qk = RANGES, 174 + offset
    module = ast.parse(source)
    for node in module.body:
        if isinstance(node, ast.FunctionDef) and node.name in ranges:
            node.body = instrument_body(node.body, ranges[node.name], offset, dense_qk if node.name == "sdpa" else None)
    ledger = [0] * len(STAGES)
    namespace = {"_hs_clock": perf_counter_ns, "_hs_totals": ledger}
    exec(compile(ast.fix_missing_locations(module), "<candidate-hotspots>", "exec"), namespace)
    return namespace["sdpa"], ledger


def pin_cpu(cpu):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
    if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), 1 << cpu):
        raise ctypes.WinError(ctypes.get_last_error())


def fixture_mask(lq, lk, kind, seed):
    if kind != "shared25":
        mask = bench.generate_mask(np, lq, lk, kind, seed)
        return mask, mask
    vector = np.ones(lk, dtype=bool)
    vector[np.random.default_rng(seed).permutation(lk)[:lk // 4]] = False
    return vector, np.broadcast_to(vector, (lq, lk))


def run_case(name, fn, ledger, seeds, warmups, mask_seed, case_index):
    shape, kind, causal, zero_fraction = CASES[name]
    b, h, lq, lk, _, _ = shape
    mask, ref_mask = fixture_mask(lq, lk, kind, mask_seed)
    kwargs = {"attn_mask": mask, "is_causal": causal}
    allowed = bench.allowed_positions(np, shape, ref_mask, causal)
    zero_rows = np.flatnonzero(~allowed.any(axis=-1))
    trials = []
    functions = {"plain": candidate.sdpa, "instrumented": fn}
    for i, seed in enumerate(seeds):
        arrays = bench.generate_inputs(np, seed, shape, zero_fraction)
        supplied = (*arrays, mask) if mask is not None else arrays
        saved = tuple(x.copy() for x in supplied)
        order = ("plain", "instrumented") if (i - warmups + case_index) % 2 == 0 else ("instrumented", "plain")
        latencies, outputs = {}, {}
        for label in order:
            if label == "instrumented":
                ledger[:] = [0] * len(ledger)
            start = perf_counter_ns()
            output = functions[label](*arrays, **kwargs)
            latencies[label] = perf_counter_ns() - start
            outputs[label] = output
        expected = bench.performance_reference(np, *saved[:3], ref_mask, allowed)
        for output in outputs.values():
            bench.check_output(np, output, expected, zero_rows)
        np.testing.assert_array_equal(outputs["instrumented"], outputs["plain"])
        for x, original in zip(supplied, saved):
            np.testing.assert_array_equal(x, original)
        residue = latencies["instrumented"] - sum(ledger)
        if residue < 0:
            raise AssertionError("stage clocks overlap or escaped the containing call")
        if i >= warmups:
            stages = dict(zip(STAGES, ledger))
            stages["other"] = residue
            trials.append({"seed": seed, "order": order, "latency_ns": latencies, "stages_ns": stages})
    kept = int(np.count_nonzero(mask)) if kind == "shared25" else min(lq, lk) if causal else lk
    online = 8 * b * h * lq * kept >= candidate._ONLINE_THRESHOLD_BYTES
    panel, tile = candidate._online_block_sizes(b, h, lq, kept, causal) if online else (lq, kept)
    medians = {label: median(t["latency_ns"][label] for t in trials) for label in functions}
    stages_ns = {s: median(t["stages_ns"][s] for t in trials) for s in STAGES}
    fractions = {s: median(t["stages_ns"][s] / t["latency_ns"]["instrumented"] for t in trials) for s in STAGES}
    overhead = median(t["latency_ns"]["instrumented"] / t["latency_ns"]["plain"] - 1 for t in trials)
    print(f"{name:28} {medians['plain']/1e6:8.3f} ms  instrumented {medians['instrumented']/1e6:8.3f} ms  "
          f"paired delta {overhead:+.1%}", flush=True)
    print("  " + "  ".join(f"{s} {fractions[s]:.1%}" for s in sorted(STAGES, key=fractions.get, reverse=True) if fractions[s] >= 0.005), flush=True)
    return {"case": name, "shape": dict(zip(bench.DIMENSIONS, shape)), "explicit_mask": kind,
            "causal": causal, "retained_keys": kept, "path": "online" if online else "dense",
            "qk_blocks": [panel, tile], "median_ns": medians, "median_paired_instrumentation_delta": overhead,
            "stage_median_ns": stages_ns, "median_stage_fractions": fractions,
            "outputs_bitwise_equal_and_checked_every_call": True, "trials": trials}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--warmups", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-sleef", action="store_true")
    parser.add_argument("--require-streaming-mask", action="store_true")
    args = parser.parse_args()
    if args.warmups < 2 or args.repeats < 4 or args.repeats % 2 or args.seed < 0 or args.output.exists():
        parser.error("use >= 2 warmups, even repeats >= 4, a nonnegative seed and a new output path")
    pin_cpu(2)
    host = bench.hardware_metadata()
    if host.get("cpu_affinity") != [2] or bench.openblas_thread_limit(np) != 1:
        raise RuntimeError("expected CPU 2 and one OpenBLAS thread")
    source = Path(candidate.__file__).read_bytes()
    fn, ledger = load_instrumented(source)
    selected = list(dict.fromkeys(args.case or CASES))
    source_files = [__file__, candidate.__file__, bench.__file__]
    backend = {"native_loaded": False, "minimum_elements": None, "binary_sha256": None}
    if hasattr(candidate, "score_exp"):
        import _sleef_exp

        source_files.append(_sleef_exp.__file__)
        backend.update(native_loaded=_sleef_exp._KERNEL is not None, minimum_elements=_sleef_exp._MIN_ELEMENTS)
        if backend["native_loaded"]:
            backend["binary_sha256"] = sha256(Path(_sleef_exp.__file__).with_suffix(".dll").read_bytes()).hexdigest()
    if args.require_sleef and not backend["native_loaded"]:
        raise RuntimeError("SLEEF backend is not loaded")
    mask_backend = {"native_loaded": False, "binary_sha256": None}
    if hasattr(candidate, "_streaming_mask"):
        native_mask = candidate._streaming_mask
        source_files.append(native_mask.__file__)
        if native_mask._ADD is not None and native_mask._CHECK is not None:
            mask_backend.update(native_loaded=True, binary_sha256=sha256(
                Path(native_mask.__file__).with_suffix(".dll").read_bytes()).hexdigest())
    if args.require_streaming_mask and not mask_backend["native_loaded"]:
        raise RuntimeError("streaming-mask backend is not loaded")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=TASK, text=True).strip()
    report = {"experiment": "candidate-hotspots-1t", "candidate_reference": revision, "hardware": host,
              "exp_backend": backend, "mask_backend": mask_backend,
              "utc_started": datetime.now(timezone.utc).isoformat(), "numpy": np.__version__, "openblas_threads": 1,
              "sources_sha256": {Path(p).relative_to(TASK).as_posix(): sha256(Path(p).read_bytes()).hexdigest()
                                 for p in source_files},
              "seed": args.seed, "warmups": args.warmups, "repeats": args.repeats,
              "scope": {"clock": "perf_counter_ns wall clock, candidate only", "exp": "score exp and online row rescale exp",
                        "softmax_stats": "max, subtract max, sum, update row max and denominator",
                        "mask_stream": "fused additive bias validation and application",
                        "mask_check": "standalone validation of fallback masks or skipped causal suffixes",
                        "mask_apply": "unfused mask application and views outside the fused call",
                        "setup": "dispatch data, workspace allocation, online block views",
                        "key_compaction": "eligibility, count, indices and K/V gathers",
                        "other": "instrumented total less measured stages; includes timer bookkeeping and branch/loop overhead",
                        "share": "median of per-trial stage_ns / instrumented_total_ns; medians need not sum to 1",
                        "dense_qk": "original casts split from matmul, their temporaries released at the end of qk"}, "cases": []}
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        report["small_checks"] = {label: bench.check_small_inputs(np, implementation)
                                  for label, implementation in (("plain", candidate.sdpa), ("instrumented", fn))}
        for i, (name, sequence) in enumerate(zip(selected, np.random.SeedSequence(args.seed).spawn(len(selected)))):
            seeds = [int(seed) for seed in sequence.generate_state(args.repeats + args.warmups + 1)]
            report["cases"].append(run_case(name, fn, ledger, seeds[:-1], args.warmups, seeds[-1], i))
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
