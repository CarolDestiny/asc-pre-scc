"""Verify and time the integrated SLEEF path against the retained NumPy version."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from unittest.mock import patch
import warnings

from bench_hotspots import CASES, TASK, bench, candidate, np, pin_cpu
import _sleef_exp as backend

REFERENCE = "ace1f81"


def verify_dispatch(reference):
    kernel = backend._KERNEL
    assert kernel is not None
    native_calls = []

    def track(*args):
        native_calls.append(args[1:5])
        kernel(*args)

    checked = 0
    with patch.object(backend, "_KERNEL", track):
        # Check real native calls, non-contiguous tail views, and untouched padding.
        for rows, cols, native in ((1, 8191, False), (1, 8192, True), (3000, 3, True), (40, 3, False)):
            storage = np.full((1, 2, rows, cols + 1), -12345., dtype=np.float64)[:, :1]
            scores = storage[..., :cols]
            raw = np.resize(np.array([-np.inf, -800., -745., -709., -100., -1., 0.]), scores.shape)
            scores[...] = raw
            old_count = len(native_calls)
            backend.score_exp(scores)
            assert len(native_calls) == old_count + native
            np.testing.assert_allclose(scores, np.exp(raw), rtol=6e-16, atol=2 * np.nextafter(0., 1.))
            np.testing.assert_array_equal(scores[np.isneginf(raw)], 0.)
            np.testing.assert_array_equal(storage[..., cols:], -12345.)
            checked += 1

        # Exercise both backends on actual score tiles in an odd rectangular call.
        q, k, v = bench.generate_inputs(np, 5, (1, 2, 1537, 1539, 8, 12), stride=2)
        mask = bench.generate_mask(np, 1537, 1539, "boolean", 10)
        expected = reference(q, k, v, attn_mask=mask, is_causal=True, scale=-10.)
        real_paths = []
        score_exp = candidate.score_exp

        def observe(scores):
            before = len(native_calls)
            score_exp(scores)
            real_paths.append(len(native_calls) > before)

        with patch.object(candidate, "score_exp", observe):
            output = candidate.sdpa(q, k, v, attn_mask=mask, is_causal=True, scale=-10.)
        bench.check_output(np, output, expected, (0,))
        assert any(real_paths) and not all(real_paths)
        checked += 1

    # Missing or disabled native code must retain the original NumPy arithmetic.
    with patch.object(backend, "_KERNEL", None):
        actual = candidate.sdpa(q, k, v, attn_mask=mask, is_causal=True, scale=-10.)
    np.testing.assert_array_equal(actual, expected)
    checked += 1
    with patch.object(Path, "is_file", return_value=False):
        assert backend._load_kernel() is None
    with patch.dict(np._core._multiarray_umath.__cpu_features__, {"AVX2": False}):
        assert backend._load_kernel() is None
    return checked + 2


def digest(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append", choices=CASES)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261228)
    args = parser.parse_args()
    if args.output.exists() or args.repeats < 4 or args.repeats % 2:
        parser.error("use a fresh output path and even repeats >= 4")
    pin_cpu(2)
    hw = bench.hardware_metadata()
    if hw.get("cpu_affinity") != [2] or bench.openblas_thread_limit(np) != 1 or backend._KERNEL is None:
        raise RuntimeError("need CPU 2, one OpenBLAS thread and the SLEEF DLL")
    rev = subprocess.check_output(["git", "rev-parse", REFERENCE], cwd=TASK, text=True).strip()
    src = subprocess.check_output(["git", "show", f"{rev}:1/candidate.py"], cwd=TASK)
    ns = {}
    exec(compile(src, "<retained-candidate>", "exec"), ns)
    implementations = {"baseline": (ns["sdpa"], {}), "candidate": (candidate.sdpa, {})}
    warmups = 4
    seeds = [int(x) for x in np.random.SeedSequence(args.seed).generate_state(warmups + args.repeats + 1)]
    report = {"experiment": "integrated-sleef-score-exp", "utc_started": datetime.now(timezone.utc).isoformat(),
              "reference_commit": rev, "reference_sha256": sha256(src).hexdigest(), "hardware": hw,
              "numpy": np.__version__, "openblas_threads": 1, "warmups": warmups, "repeats": args.repeats,
              "seed": args.seed, "speedup_definition": "same-run ace1f81 median / integrated SLEEF median",
              "dll_sha256": digest(Path(backend.__file__).with_suffix(".dll")), "minimum_elements": backend._MIN_ELEMENTS,
              "sources_sha256": {Path(p).relative_to(TASK).as_posix(): digest(p) for p in
                                  (__file__, candidate.__file__, backend.__file__, bench.__file__,
                                   Path(__file__).with_name("sleef_exp.cpp"), Path(__file__).with_name("bench_hotspots.py"))},
              "cases": []}
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        report["dispatch_checks"] = verify_dispatch(ns["sdpa"])
        report["small_checks"] = {name: bench.check_small_inputs(np, fn) for name, (fn, _) in implementations.items()}
        for name in dict.fromkeys(args.case or (n for n, case in CASES.items() if case[1] != "shared25")):
            shape, kind, causal, zeros = CASES[name]
            if kind == "shared25":
                parser.error("the historical paired harness does not support shared25")
            row = bench.run_case(np, (name, shape, kind, causal, zeros), implementations, seeds[:-1], seeds[-1], warmups)
            row["wins"] = sum(t["latency_ns"]["candidate"] < t["latency_ns"]["baseline"] for t in row["trials"])
            report["cases"].append(row)
            m = row["median_ns"]
            print(f"{name:27} {m['baseline']/1e6:8.3f} -> {m['candidate']/1e6:8.3f} ms "
                  f"{row['speedup']:.3f}x ({row['wins']}/{args.repeats})", flush=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
