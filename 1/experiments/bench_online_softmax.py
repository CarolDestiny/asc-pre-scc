"""Single-thread paired full-SDPA comparison of tiled online Softmax and v04."""

import argparse
import ctypes
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import warnings
from unittest.mock import patch

TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK))
import bench_sdpa as bench

for variable in bench.THREAD_VARS:
    os.environ[variable] = "1"
import numpy as np
import online_softmax as online

V04 = "7c003651bf05f6f3492a86a70814d0c932b1897c"
RETAINED_ONLINE = "71cc609"
RETAINED_PRESCALE = "c133845"
RETAINED_MASK_VALIDATION = "8f31e4b"
RETAINED_CAUSAL_BOOLEAN = "12f0bf7"
CAUSAL_PRUNING_CASES = (
    "long_square_causal", "long_square_boolean_causal", "odd_square_causal",
    "cropped_rect_additive_causal", "shorter_keys_causal", "large_batch2_causal",
    "long_queries_causal", "long_square", "mask_causal",
)
CAUSAL_BOOLEAN_CASES = (
    "mask_boolean_causal", "mask_causal", "mask_boolean", "large_batch2_boolean_causal",
    "large_batch2_causal", "long_square_boolean_causal", "long_square_causal",
    "long_rect_boolean_causal",
)
MASK_CASES = ("mask_none", "mask_additive", "large_square1024", "large_square1024_additive",
              "long_keys", "long_keys_additive64", "long_square", "long_square_additive",
              "large_rect_additive_causal")
PRESCALE_CASES = (
    "shape_short64", "mask_none", "short_keys", "wide_features_small", "large_square1024",
    "large_batch2_causal", "large_rect_additive_causal", "long_keys", "long_keys_additive",
    "long_queries_causal", "long_square",
)
NAMES = ("shape_short64", "mask_none", "large_square1024", "large_batch2_causal",
         "large_rect_additive_causal")
CASES = {case[0]: case for case in bench.CASES if case[0] in NAMES}
for case in (
    ("long_keys", (1, 1, 256, 8192, 64, 64), "none", False, 0),
    ("long_keys_boolean", (1, 1, 256, 8192, 64, 64), "boolean", False, 0),
    ("long_keys_additive", (1, 1, 256, 8192, 128, 64), "additive", False, 0),
    ("long_square", (1, 1, 2048, 2048, 64, 64), "none", False, 0),
    ("long_square_causal", (1, 1, 2048, 2048, 64, 64), "none", True, 0),
):
    CASES[case[0]] = case
ONLINE_CASES = tuple(CASES)
for case in (
    ("short_keys", (1, 4, 512, 64, 64, 64), "none", False, 0),
    ("wide_features_small", (1, 4, 16, 32, 256, 32), "none", False, 0),
    ("long_queries_causal", (1, 1, 8192, 256, 64, 64), "none", True, 0),
    ("mask_additive", (1, 4, 256, 256, 64, 64), "additive", False, 0),
    ("large_square1024_additive", (1, 4, 1024, 1024, 64, 64), "additive", False, 0),
    ("long_keys_additive64", (1, 1, 256, 8192, 64, 64), "additive", False, 0),
    ("long_square_additive", (1, 1, 2048, 2048, 64, 64), "additive", False, 0),
    ("mask_boolean_causal", (1, 4, 256, 256, 64, 64), "boolean", True, 0),
    ("mask_causal", (1, 4, 256, 256, 64, 64), "none", True, 0),
    ("mask_boolean", (1, 4, 256, 256, 64, 64), "boolean", False, 0),
    ("large_batch2_boolean_causal", (2, 4, 1024, 1024, 64, 64), "boolean", True, 0),
    ("long_square_boolean_causal", (1, 1, 2048, 2048, 64, 64), "boolean", True, 0),
    ("long_rect_boolean_causal", (1, 4, 1024, 2049, 64, 64), "boolean", True, 0),
    ("odd_square_causal", (1, 1, 1537, 1537, 64, 64), "none", True, 0),
    ("cropped_rect_additive_causal", (1, 1, 1536, 2049, 64, 64), "additive", True, 0),
    ("shorter_keys_causal", (1, 1, 2304, 1536, 64, 64), "none", True, 0),
):
    CASES[case[0]] = case


def check_online_transitions(fn):
    # Mix an all-masked prefix, a later winning maximum, an entirely masked row,
    # and nearly tied large dots on opposite sides of a key-block boundary.
    n = 2 * online.KEY_BLOCK + 3
    q = np.full((2, 2, 4, 128), 10, dtype=np.float32)[::-1, :, :, ::2]
    k = np.full((2, 2, n, 128), 10, dtype=np.float32)[:, :, ::-1, ::2]
    k[..., -1, 0] = np.nextafter(np.float32(10), np.float32(0))
    v = np.zeros((2, 2, n, 2), dtype=np.float32)
    v[..., 0, :] = -10
    v[..., online.KEY_BLOCK, :] = 10
    v[..., -1, :] = -10
    bias = np.full((2, 1, 4, n), -np.inf)
    bias[..., 0, (online.KEY_BLOCK, n - 1)] = 0
    bias[..., 2, (0, online.KEY_BLOCK)] = (-100, 100)
    bias[..., 3, 0] = 0
    qkv = (q, k, v)
    for mask, causal, scale in ((bias, False, 10.0), (np.isfinite(bias), False, 10.0),
                                 (bias, True, 10.0), (bias, False, -10.0)):
        saved = [x.copy() for x in (*qkv, mask)]
        expected = bench.small_reference(np, *qkv, attn_mask=mask, is_causal=causal, scale=scale)
        actual = fn(*qkv, attn_mask=mask, is_causal=causal, scale=scale)
        bench.check_output(np, actual, expected, (1,))
        if np.any(actual[np.all(expected == 0, axis=-1)] != 0):
            raise AssertionError("expected exact zero for empty or zero-valued rows")
        for original, after in zip(saved, (*qkv, mask)):
            np.testing.assert_array_equal(after, original)
    for invalid in (np.empty((4, n - 1), dtype=bool), np.r_[np.zeros(n - 1), np.inf],
                    np.r_[np.zeros(n - 1), np.nan], np.r_[np.zeros(n - 1), 1e4 + 1]):
        try:
            fn(*qkv, attn_mask=invalid, is_causal=True)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted invalid mask in causal tail")
    return 8


def check_dispatch(candidate):
    # Test both sides of the actual byte threshold and a causal shape whose
    # untrimmed score matrix would otherwise trigger the online path.
    lq = 256
    threshold_keys = candidate._ONLINE_THRESHOLD_BYTES // (8 * lq)
    q = np.ones((1, 1, lq, 1), dtype=np.float32)
    k = np.ones((1, 1, threshold_keys, 1), dtype=np.float32)
    for kept, causal, expect_online in ((threshold_keys - 1, False, False),
                                        (threshold_keys, False, True),
                                        (threshold_keys, True, False)):
        with patch.object(candidate, "_online_sdpa", wraps=candidate._online_sdpa) as online_call:
            actual = candidate.sdpa(q, k[..., :kept, :], k[..., :kept, :], is_causal=causal)
            assert online_call.call_count == int(expect_online)
            np.testing.assert_array_equal(actual, np.ones_like(q))
    return 3


def check_prescale_edges(fn):
    checks = 0
    for lq, lk in ((3, 7), (7, 3)):
        q = np.full((1, 2, lq, 128), 10, dtype=np.float32)[..., ::2]
        k = np.full((1, 2, lk, 128), 10, dtype=np.float32)[..., ::-2]
        k[..., 1, 0] = np.nextafter(np.float32(10), np.float32(0))
        v = np.zeros((1, 2, lk, 1), dtype=np.float32)
        v[..., 0, :] = 10
        v[..., 1, :] = -10
        mask = np.full((lq, lk), -np.inf)
        mask[:-1, :2] = (1e4 - 1e-5, 1e4)
        saved = [a.copy() for a in (q, k, v, mask)]
        for scale in (-10.0, -0.1, 0.0, 0.1, 1.0, 10.0):
            opts = {"attn_mask": mask, "scale": scale}
            expected = bench.small_reference(np, q, k, v, **opts)
            actual = fn(q, k, v, **opts)
            bench.check_output(np, actual, expected, (lq - 1,))
            checks += 1
        for original, after in zip(saved, (q, k, v, mask)):
            np.testing.assert_array_equal(after, original)
    return checks


def check_mask_bounds(previous, current):
    checks = 0
    for dtype in (np.float16, np.float32, np.float64):
        for values in ([], [0], [-np.inf], [-10000, 10000, -np.inf],
                       [-10016, -np.inf], [10016, -np.inf], [np.nan, -np.inf],
                       [np.inf, -np.inf], [np.nan, 10016]):
            mask = np.asarray(values, dtype=dtype)
            for view in (mask, mask[::-1]):
                try:
                    previous(view)
                except ValueError as expected:
                    try:
                        current(view)
                    except ValueError as actual:
                        assert str(actual) == str(expected)
                    else:
                        raise AssertionError(f"accepted invalid mask {view}")
                else:
                    assert current(view) is view
                checks += 1
    return checks


def check_causal_boolean(candidate, previous):
    checks = 0
    for lq, lk in ((7, 11), (11, 7)):
        q, k, v = bench.generate_inputs(np, 23, (2, 3, lq, lk, 5, 3), stride=2)
        i, j = np.arange(lq)[:, None], np.arange(lk)[None, :]
        shared = ((i + j) % 3 != 0)[::-1, ::-1]
        shared[0] = False
        per_head = np.broadcast_to(shared, (1, 3, lq, lk)).copy()
        per_head[:, 1, 1:, :] = False
        per_batch = np.broadcast_to(shared, (2, 1, lq, lk)).copy()
        per_batch[1, :, 1:, :] = True
        masks = (shared, shared[None, None], shared[0, 0], shared[:1], shared[:, :1],
                 np.broadcast_to(shared, (2, 3, lq, lk)), per_head, per_batch)
        for mask in masks:
            saved = tuple(array.copy() for array in (q, k, v, mask))
            opts = {"attn_mask": mask, "is_causal": True}
            expected = bench.small_reference(np, q, k, v, **opts)
            for threshold in (0, 1 << 60):
                # Force multiple query and key blocks as well as the dense path.
                with patch.object(candidate, "_ONLINE_THRESHOLD_BYTES", threshold), patch.object(
                    candidate, "_KEY_BLOCK", 3
                ), patch.object(candidate, "_SCORE_WORKSPACE_BYTES", 8 * 2 * 3 * 4 * 3):
                    got = candidate.sdpa(q, k, v, **opts)
                bench.check_output(np, got, expected, (0,))
                np.testing.assert_array_equal(got[np.all(expected == 0, axis=-1)], 0)
                checks += 1
            # Verify the exact mask semantics independently of float64 summation order.
            bench.check_output(np, previous(q, k, v, **opts), expected, (0,))
            for actual, original in zip((q, k, v, mask), saved):
                np.testing.assert_array_equal(actual, original)
    return checks


def check_causal_pruning(candidate, previous):
    # Exercise the dispatch boundaries without allocating large tensors.
    for b, h, lq, kept, causal, expected in (
        (1, 1, 2048, 2048, True, 1024),
        (1, 1, 1537, 1537, True, 769),
        (1, 1, 2304, 1536, True, 768),
        (1, 1, 1024, 1024, True, 512),
        (1, 1, 1024, 1023, True, 1024),
        (2, 4, 1024, 1024, True, 256),
        (1, 1, 2048, 2048, False, 2048),
    ):
        assert candidate._online_block_sizes(b, h, lq, kept, causal) == (expected, 256)
    # Force the online path and give the clipped tail mask a nontrivial stride.
    lq, lk = 1025, 1031
    q, k, v = bench.generate_inputs(np, 39, (1, 1, lq, lk, 3, 2), stride=2)
    mask = np.zeros((lq, 2 * lk), dtype=np.float64)[:, ::2]
    mask[0] = -np.inf
    opts = {"attn_mask": mask, "is_causal": True, "scale": -0.1}
    expected = previous(q, k, v, **opts)
    with patch.object(candidate, "_ONLINE_THRESHOLD_BYTES", 0):
        bench.check_output(np, candidate.sdpa(q, k, v, **opts), expected, (0,))
        mask[0, -1] = np.inf
        try:
            candidate.sdpa(q, k, v, **opts)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted +inf in the cropped mask tail")
    return 9


def planned_scores(b, h, lq, kept, query_block, is_causal):
    total = 0
    for start in range(0, lq, query_block):
        stop = min(lq, start + query_block)
        total += (stop - start) * (min(kept, stop) if is_causal else kept)
    return b * h * total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", choices=CASES)
    parser.add_argument("--integrated", action="store_true", help="benchmark candidate.sdpa with its size dispatch")
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument("--prescale", action="store_true", help="compare candidate.sdpa against the retained online version")
    experiment.add_argument("--mask-validation", action="store_true", help="compare candidate.sdpa against the retained prescale version")
    experiment.add_argument("--causal-boolean", action="store_true", help="compare shared-mask fusion against 8f31e4b")
    experiment.add_argument("--causal-pruning", action="store_true", help="compare query-panel pruning against 12f0bf7")
    parser.add_argument("--key-block", type=int, default=online.KEY_BLOCK)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.repeats < 4 or args.repeats % 2 or args.key_block < 1 or args.seed < 0 or args.output.exists():
        parser.error("need positive block size, an even repeat count >= 4, a nonnegative seed and a new output")
    online.KEY_BLOCK = args.key_block
    if sys.platform == "win32":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), 1 << 2):
            raise ctypes.WinError(ctypes.get_last_error())
    hardware = bench.hardware_metadata()
    blas_threads = bench.openblas_thread_limit(np)
    if sys.platform == "win32" and (hardware.get("cpu_affinity") != [2] or blas_threads != 1):
        raise RuntimeError("did not verify one OpenBLAS thread and CPU 2 affinity")
    if args.causal_pruning:
        reference = RETAINED_CAUSAL_BOOLEAN
    elif args.causal_boolean:
        reference = RETAINED_MASK_VALIDATION
    else:
        reference = RETAINED_PRESCALE if args.mask_validation else RETAINED_ONLINE if args.prescale else V04
    commit = subprocess.check_output(["git", "rev-parse", reference], cwd=TASK.parent, text=True).strip()
    source = subprocess.check_output(["git", "show", f"{commit}:1/candidate.py"], cwd=TASK.parent)
    namespace = {}
    exec(compile(source, f"{reference}/1/candidate.py", "exec"), namespace)
    candidate = None
    target = online.sdpa
    if args.integrated or args.prescale or args.mask_validation or args.causal_boolean or args.causal_pruning:
        import candidate
        if args.key_block != candidate._KEY_BLOCK:
            parser.error("--integrated uses the candidate's fixed key block")
        target = candidate.sdpa
    implementations = {"baseline": (namespace["sdpa"], {}), "candidate": (target, {})}
    warmups = 2
    children = np.random.SeedSequence(args.seed).spawn(warmups + args.repeats + 1)
    seeds = [int(child.generate_state(1)[0]) for child in children]
    report = {
        "mode": "full-sdpa-online-softmax-vs-v04", "utc_started": datetime.now(timezone.utc).isoformat(),
        "hardware": hardware, "numpy": np.__version__, "blas_threads": blas_threads,
        "v04_commit": V04, "v04_sha256": sha256(source).hexdigest(),
        "sources_sha256": {str(Path(p).relative_to(TASK)): sha256(Path(p).read_bytes()).hexdigest()
                           for p in (__file__, online.__file__, bench.__file__)},
        "trial_labels": {"baseline": "v04", "candidate": "online Softmax"},
        "speedup_definition": "same-run v04 median / online Softmax median", "key_block": args.key_block,
        "score_workspace_budget_bytes": online.SCORE_WORKSPACE_BYTES,
        "warmups": warmups, "repeats": args.repeats, "seed": args.seed, "cases": [],
    }
    if candidate is not None:
        report["mode"] = "full-sdpa-integrated-online-softmax-vs-v04"
        report["trial_labels"]["candidate"] = "integrated candidate"
        report["speedup_definition"] = "same-run v04 median / integrated candidate median"
        report["online_threshold_bytes"] = candidate._ONLINE_THRESHOLD_BYTES
        report["score_workspace_budget_bytes"] = candidate._SCORE_WORKSPACE_BYTES
        report["sources_sha256"]["candidate.py"] = sha256(Path(candidate.__file__).read_bytes()).hexdigest()
    if args.prescale:
        report["mode"] = "full-sdpa-prescale-vs-retained-online"
        del report["v04_commit"], report["v04_sha256"]
        report["reference_commit"] = commit
        report["reference_sha256"] = sha256(source).hexdigest()
        report["trial_labels"] = {"baseline": reference, "candidate": "online path scales during FP64 operand conversion"}
        report["speedup_definition"] = "same-run retained online median / online-only prescale median"
    if args.mask_validation:
        report["mode"] = "full-sdpa-mask-validation-vs-retained-prescale"
        del report["v04_commit"], report["v04_sha256"]
        report["reference_commit"] = commit
        report["reference_sha256"] = sha256(source).hexdigest()
        report["trial_labels"] = {"baseline": reference, "candidate": "additive mask bounds reductions"}
        report["speedup_definition"] = "same-run retained prescale median / updated mask validation median"
    if args.causal_boolean:
        report["mode"] = "full-sdpa-shared-causal-boolean-vs-retained"
        del report["v04_commit"], report["v04_sha256"]
        report["reference_commit"] = commit
        report["reference_sha256"] = sha256(source).hexdigest()
        report["trial_labels"] = {"baseline": reference, "candidate": "shared causal and boolean mask fusion"}
        report["speedup_definition"] = "same-run retained median / fused-mask median"
    if args.causal_pruning:
        report["mode"] = "full-sdpa-causal-query-pruning-vs-retained"
        del report["v04_commit"], report["v04_sha256"]
        report["reference_commit"] = commit
        report["reference_sha256"] = sha256(source).hexdigest()
        report["trial_labels"] = {"baseline": reference, "candidate": "split unpruned long causal query panels"}
        report["speedup_definition"] = "same-run retained median / causal query pruning median"
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        report["small_checks"] = {name: bench.check_small_inputs(np, fn) for name, (fn, _) in implementations.items()}
        if candidate is None:
            report["transition_and_mask_checks"] = check_online_transitions(target)
        else:
            report["dispatch_checks"] = check_dispatch(candidate)
            # Exercise the online path even on the small numerical edge cases.
            with patch.object(candidate, "_ONLINE_THRESHOLD_BYTES", 0):
                report["small_checks"]["forced_online"] = bench.check_small_inputs(np, target)
                report["transition_and_mask_checks"] = check_online_transitions(target)
            if args.prescale:
                with patch.object(candidate, "_ONLINE_THRESHOLD_BYTES", 1 << 60):
                    dense_checks = check_prescale_edges(target)
                with patch.object(candidate, "_ONLINE_THRESHOLD_BYTES", 0), patch.object(candidate, "_KEY_BLOCK", 2):
                    online_checks = check_prescale_edges(target)
                report["prescale_edge_checks"] = {"dense": dense_checks, "online": online_checks}
        if args.mask_validation:
            report["mask_bounds_checks"] = check_mask_bounds(namespace["_validated_mask"], candidate._validated_mask)
        print(f"Correctness prechecks: {report['small_checks']}, online-specific: {report['transition_and_mask_checks']}", flush=True)
        if args.causal_pruning:
            report["causal_pruning_checks"] = check_causal_pruning(candidate, namespace["sdpa"])
            default_cases = CAUSAL_PRUNING_CASES
        elif args.causal_boolean:
            report["causal_boolean_checks"] = check_causal_boolean(candidate, namespace["sdpa"])
            default_cases = CAUSAL_BOOLEAN_CASES
        else:
            default_cases = MASK_CASES if args.mask_validation else PRESCALE_CASES if args.prescale else ONLINE_CASES
        names = args.case or default_cases
        for name in dict.fromkeys(names):
            case = CASES[name]
            data = bench.run_case(np, case, implementations, seeds[:-1], seeds[-1], warmups)
            b, h, lq, lk, _, _ = case[1]
            kept = min(lq, lk) if case[3] else lk
            dense_bytes = 8 * b * h * lq * kept
            if candidate is None:
                k_block = min(args.key_block, kept)
                q_block = min(lq, max(1, online.SCORE_WORKSPACE_BYTES // (8 * b * h * k_block)))
                path = "online"
            elif dense_bytes >= candidate._ONLINE_THRESHOLD_BYTES:
                q_block, k_block = candidate._online_block_sizes(b, h, lq, kept, case[3])
                path = "online"
            else:
                q_block, k_block = lq, kept
                path = "dense"
            data["candidate_path"] = path
            data["score_workspace_bytes"] = b * h * q_block * k_block * 8
            data["effective_q_and_k_blocks"] = [q_block, k_block]
            data["v04_score_bytes"] = dense_bytes
            if args.causal_pruning:
                old_q, old_k = namespace["_online_block_sizes"](b, h, lq, kept) if path == "online" else (lq, kept)
                data["reference_q_and_k_blocks"] = [old_q, old_k]
                data["planned_score_positions"] = {
                    "reference": planned_scores(b, h, lq, kept, old_q, case[3] and path == "online"),
                    "candidate": planned_scores(b, h, lq, kept, q_block, case[3] and path == "online"),
                }
            if args.prescale:
                data["prescaled_operand"] = ("q" if lq <= kept else "k") if path == "online" else None
            data["wins"] = sum(t["latency_ns"]["candidate"] < t["latency_ns"]["baseline"] for t in data["trials"])
            for side in implementations:
                assert data["median_ns"][side] == median(t["latency_ns"][side] for t in data["trials"])
            t = data["median_ns"]
            print(f"{name:28} {t['baseline']/1e6:8.3f} -> {t['candidate']/1e6:8.3f} ms  "
                  f"{data['speedup']:.3f}x  {data['wins']}/{args.repeats}", flush=True)
            report["cases"].append(data)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
