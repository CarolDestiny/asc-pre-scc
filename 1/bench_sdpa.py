"""SDPA correctness and paired CPU timing; select core or stress cases."""

import argparse
import ctypes
import hashlib
import importlib
import inspect
from itertools import permutations
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import warnings
from pathlib import Path
from time import perf_counter_ns

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")
DIMENSIONS = ("B", "H", "Lq", "Lk", "D", "Dv")
CONTROL = (1, 4, 256, 256, 64, 64)
# name, shape, explicit mask, causal, Q/K/V zero probability
CASES = (
    ("mask_none", CONTROL, "none", False, 0),
    ("mask_causal", CONTROL, "none", True, 0),
    ("mask_boolean", CONTROL, "boolean", False, 0),
    ("mask_boolean_causal", CONTROL, "boolean", True, 0),
    ("mask_additive", CONTROL, "additive", False, 0),
    ("mask_additive_causal", CONTROL, "additive", True, 0),
    ("shape_short64", (1, 4, 64, 64, 64, 64), "none", False, 0),
    ("shape_head1", (1, 1, 256, 256, 64, 64), "none", False, 0),
    ("shape_head16", (1, 16, 256, 256, 64, 64), "none", False, 0),
    ("shape_batch2", (2, 4, 256, 256, 64, 64), "none", False, 0),
    ("shape_batch4", (4, 4, 256, 256, 64, 64), "none", False, 0),
    ("shape_short_query", (1, 4, 64, 512, 64, 64), "none", False, 0),
    ("shape_short_key", (1, 4, 512, 64, 64, 64), "none", False, 0),
    ("shape_value32", (1, 4, 256, 256, 64, 32), "none", False, 0),
    ("sparse_block", CONTROL, "block", False, 0),
    ("sparse_random", CONTROL, "random", False, 0),
    ("sparse_qkv90", CONTROL, "none", False, 0.90),
    ("large_square1024", (1, 4, 1024, 1024, 64, 64), "none", False, 0),
    ("large_batch2_causal", (2, 4, 1024, 1024, 64, 64), "none", True, 0),
    ("large_rect_additive_causal", (1, 4, 1024, 2048, 64, 64), "additive", True, 0),
)
STRESS_MASK_SHAPE = (2, 16, 2048, 2048, 64, 64)
STRESS_SPARSE_SHAPE = (1, 16, 2048, 2048, 64, 64)
STRESS_CASES = (
    ("stress_mask_none", STRESS_MASK_SHAPE, "none", False, 0),
    ("stress_mask_causal", STRESS_MASK_SHAPE, "none", True, 0),
    ("stress_mask_boolean", STRESS_MASK_SHAPE, "boolean", False, 0),
    ("stress_mask_boolean_causal", STRESS_MASK_SHAPE, "boolean", True, 0),
    ("stress_mask_additive", STRESS_MASK_SHAPE, "additive", False, 0),
    ("stress_mask_additive_causal", STRESS_MASK_SHAPE, "additive", True, 0),
    ("stress_batch32", (32, 4, 1024, 1024, 64, 64), "none", False, 0),
    ("stress_head32", (1, 32, 2048, 2048, 64, 64), "none", False, 0),
    ("stress_long4096", (1, 8, 4096, 4096, 64, 64), "none", False, 0),
    ("stress_long8192", (1, 2, 8192, 8192, 64, 64), "none", False, 0),
    ("stress_batch8_head16", (8, 16, 1024, 1024, 64, 64), "none", False, 0),
    ("stress_all_large", (4, 32, 1536, 1536, 64, 64), "none", True, 0),
    ("stress_rect_short_query", (2, 16, 256, 8192, 128, 64), "none", False, 0),
    ("stress_rect_short_key", (2, 16, 8192, 256, 128, 64), "none", False, 0),
    ("stress_width128", (1, 16, 2048, 2048, 128, 128), "none", False, 0),
    ("stress_strided128", (1, 16, 2048, 2048, 128, 128), "none", False, 0),
    ("stress_sparse_dense_control", STRESS_SPARSE_SHAPE, "none", False, 0),
    ("stress_sparse_block", STRESS_SPARSE_SHAPE, "block", False, 0),
    ("stress_sparse_random", STRESS_SPARSE_SHAPE, "random", False, 0),
    ("stress_sparse_qkv90", STRESS_SPARSE_SHAPE, "none", False, 0.90),
)


def score_bytes(shape):
    return 8 * math.prod(shape[:4])


def memory_estimate(case, *, stride=1):
    """Planning estimate, not measured RSS: dense arrays, I/O, and workspace."""
    _, shape, _, _, _ = case
    b, h, lq, lk, d, dv = shape
    input_elements = b * h * (lq * d + lk * (d + dv))
    output_elements = b * h * lq * dv
    input_bytes = 32 * input_elements + 12 * (stride - 1) * input_elements
    return 4 * score_bytes(shape) + input_bytes + 32 * output_elements + 64 * lq * lk + 256 * (1 << 20)


def available_memory():
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
                (name, ctypes.c_uint64) for name in ("total_physical", "available_physical", "total_page", "available_page", "total_virtual", "available_virtual", "available_extended")
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.available_physical
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    return None


def command(*args):
    try:
        return subprocess.check_output(args, encoding="utf-8", errors="replace", stderr=subprocess.DEVNULL, timeout=15).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def hardware_metadata():
    if os.name != "nt":
        return {"cpu_model": platform.processor(), "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None}
    info = command(
        "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
        "[Console]::OutputEncoding=[Text.Encoding]::UTF8; "
        "$cpu = @(Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors); "
        "@{cpus=$cpu; ram_bytes=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory} | ConvertTo-Json -Compress",
    )
    result = json.loads(info) if info else {}
    result["power_plan"] = command("powercfg.exe", "/getactivescheme")

    class PowerStatus(ctypes.Structure):
        _fields_ = [("ac", ctypes.c_ubyte), ("battery_flag", ctypes.c_ubyte),
                    ("battery_percent", ctypes.c_ubyte), ("system_status", ctypes.c_ubyte),
                    ("battery_life_time", ctypes.c_uint32), ("battery_full_life_time", ctypes.c_uint32)]

    status = PowerStatus()
    kernel = ctypes.windll.kernel32
    if kernel.GetSystemPowerStatus(ctypes.byref(status)):
        result["power_source"] = {0: "battery", 1: "ac"}.get(status.ac)
    mask, system_mask = ctypes.c_size_t(), ctypes.c_size_t()
    if kernel.GetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.byref(mask), ctypes.byref(system_mask)):
        result["cpu_affinity"] = [i for i in range(mask.value.bit_length()) if mask.value & (1 << i)]
    return result


def openblas_thread_limit(np):
    # Query the bundled Windows OpenBLAS runtime without extra dependencies.
    if os.name == "nt":
        libs = Path(np.__file__).resolve().parent.parent / "numpy.libs"
        for path in libs.glob("*openblas*.dll"):
            library = ctypes.CDLL(str(path))
            for symbol in ("scipy_openblas_get_num_threads64_", "openblas_get_num_threads"):
                getter = getattr(library, symbol, None)
                if getter is not None:
                    getter.argtypes = []
                    getter.restype = ctypes.c_int
                    return getter()
    return None


def load_implementation(target):
    module, name = target.split(":", 1)
    fn = getattr(importlib.import_module(module), name)
    path = Path(inspect.getfile(fn))
    record = {"target": target, "file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    if target == "candidate:sdpa":
        record["requested_kernel"] = os.environ.get("SDPA_KERNEL", "numpy")
        if record["requested_kernel"] == "numpy":
            retained = path.with_name("_numpy_sdpa.py")
            if retained.is_file():
                record[retained.name + "_sha256"] = hashlib.sha256(retained.read_bytes()).hexdigest()
        else:
            for filename in ("fused.cpp", "fused_avx2.dll"):
                native_file = path.with_name(filename)
                if native_file.is_file():
                    record[filename + "_sha256"] = hashlib.sha256(native_file.read_bytes()).hexdigest()
    return fn, record


def generate_inputs(np, seed, shape, zero_fraction=0, stride=1):
    b, h, lq, lk, d, dv = shape
    rng = np.random.default_rng(seed)
    arrays = tuple(
        rng.uniform(-10, 10, (b, h, length, width * stride)).astype(np.float32)[..., ::stride]
        for length, width in ((lq, d), (lk, d), (lk, dv))
    )
    if zero_fraction:
        for array in arrays:
            array[rng.random(array.shape) < zero_fraction] = 0
    return arrays


def generate_mask(np, lq, lk, kind, seed):
    if kind == "none":
        return None
    if kind == "random":
        kept = min(32, lk)
        if kept == lk:
            return np.ones((lq, lk), dtype=bool)
        indices = np.random.default_rng(seed).random((lq, lk)).argpartition(kept - 1, axis=-1)[:, :kept]
        mask = np.zeros((lq, lk), dtype=bool)
        np.put_along_axis(mask, indices, True, axis=-1)
        return mask
    i, j = np.arange(lq)[:, None], np.arange(lk)[None, :]
    if kind == "block":
        return i // 32 == j // 32
    allow = (i + j) % 3 != 0
    allow[0] = False  # Exercise the fully masked path in both explicit mask types.
    if kind == "boolean":
        return allow
    return np.where(allow, ((i + j) % 7 - 3) / 4, -np.inf)


def allowed_positions(np, shape, mask, causal):
    lq, lk = shape[2:4]
    allowed = np.ones((lq, lk), dtype=bool)
    if mask is not None:
        allowed &= mask if mask.dtype == np.bool_ else np.isfinite(mask)
    if causal:
        allowed &= np.arange(lk)[None, :] <= np.arange(lq)[:, None]
    return allowed


def small_reference(np, q, k, v, *, attn_mask=None, is_causal=False, scale=None):
    """Scalar reference, independent of the matrix-multiplication code."""
    b, h, lq, d = q.shape
    lk, dv = v.shape[-2:]
    factor = 1 / math.sqrt(d) if scale is None else scale
    out = np.zeros((b, h, lq, dv), dtype=np.float64)
    mask = np.broadcast_to(attn_mask, (b, h, lq, lk)) if attn_mask is not None else None
    for batch, head, i in np.ndindex(b, h, lq):
        scores = []
        for j in range(min(i + 1, lk) if is_causal else lk):
            bias = 0.0 if mask is None else mask[batch, head, i, j].item()
            if bias is False or bias == -math.inf:
                continue
            dot = math.fsum(float(x) * float(y) for x, y in zip(q[batch, head, i], k[batch, head, j]))
            scores.append((j, dot * factor + (0 if bias is True else bias)))
        if scores:
            maximum = max(score for _, score in scores)
            weights = [(j, math.exp(score - maximum)) for j, score in scores]
            denominator = math.fsum(w for _, w in weights)
            for c in range(dv):
                out[batch, head, i, c] = math.fsum(w * float(v[batch, head, j, c]) for j, w in weights) / denominator
    return out


def check_output(np, actual, expected, zero_rows):
    if actual.shape != expected.shape or actual.dtype != np.float32 or not np.isfinite(actual).all():
        raise AssertionError(f"expected finite float32 output of shape {expected.shape}")
    if np.any(np.abs(actual - expected) > 1e-4 + 1e-3 * np.abs(expected)):
        raise AssertionError("elementwise tolerance exceeded")
    if len(zero_rows) and np.any(actual[..., zero_rows, :] != 0):
        raise AssertionError("fully masked row did not return exactly zero")


def check_small_inputs(np, fn):
    rect = generate_inputs(np, 42, (2, 4, 4, 7, 32, 64))
    boolean = np.array([[1, 0, 1, 0, 1, 0, 1], [0] * 7, [1] * 7, [1] * 7], dtype=bool)
    additive = np.array([0, -np.inf, 1e4, -1e4, -np.inf, 2.5, -3.5])
    strided = generate_inputs(np, 3, (1, 4, 4, 7, 64, 32), stride=2)
    q = np.full((1, 1, 2, 64), 10, dtype=np.float32)
    k = np.full((1, 1, 3, 64), 10, dtype=np.float32)
    k[0, 0, 1, 0] = np.nextafter(np.float32(10), np.float32(0))
    k[0, 0, 2] = -10
    v = np.array([[[[-10, 10], [10, -10], [3, 5]]]], dtype=np.float32)
    # Only a few visible keys across three tiles. Row 512 sees its first key
    # in the last tile; row 513 mixes all three with a rising logit maximum.
    tiled = generate_inputs(np, 4, (1, 1, 514, 517, 1, 3))
    tiled[0].fill(1)
    tiled[1][0, 0, [0, 256, 513], 0] = [1000, 1001, 1002]
    tiled_mask = np.zeros((514, 517), dtype=bool)
    tiled_mask[512, 512:] = True
    tiled_mask[513, [0, 256, 513, 516]] = True
    cases = (
        (tiled, {"attn_mask": tiled_mask, "is_causal": True}, np.arange(512)),
        (generate_inputs(np, 1, (1, 1, 5, 5, 32, 32)), {}, ()),
        (rect, {}, ()),
        (rect, {"is_causal": True}, ()),
        (generate_inputs(np, 2, (1, 4, 7, 4, 64, 32)), {"is_causal": True}, ()),
        (rect, {"attn_mask": boolean}, (1,)),
        (rect, {"attn_mask": boolean, "is_causal": True}, (1,)),
        (rect, {"attn_mask": additive, "scale": 0.5}, ()),
        (rect, {"attn_mask": np.full((4, 1), -np.inf), "is_causal": True}, (0, 1, 2, 3)),
        (strided, {"scale": -0.75}, ()),
        (strided, {"scale": 0.0}, ()),
        ((q, k, v), {"attn_mask": np.array([1e4, 1e4 - 1e-5, -np.inf]), "scale": 10.0}, ()),
    )
    for arrays, kwargs, zero_rows in cases:
        expected = small_reference(np, *arrays, **kwargs)
        supplied = (*arrays, kwargs["attn_mask"]) if "attn_mask" in kwargs else arrays
        saved = tuple(array.copy() for array in supplied)
        check_output(np, fn(*arrays, **kwargs), expected, zero_rows)
        for actual, original in zip(supplied, saved):
            np.testing.assert_array_equal(actual, original, err_msg="input was modified")
    return len(cases)


def performance_reference(np, q, k, v, mask, allowed, *, scale=None):
    """Untimed float64 check, using independent per-head dot contractions."""
    lq, d = q.shape[-2:]
    # Bound each reference score tile to 8 MiB; never build a full batched score tensor.
    block = min(lq, max(1, (8 << 20) // (8 * k.shape[-2])))
    output = np.empty((*q.shape[:-1], v.shape[-1]), dtype=np.float64)
    for b, h in np.ndindex(q.shape[:2]):
        key_t = k[b, h].astype(np.float64).T
        value = v[b, h].astype(np.float64)
        for start in range(0, lq, block):
            rows = slice(start, start + block)
            scores = np.dot(q[b, h, rows].astype(np.float64), key_t)
            if scale is None:
                scores /= math.sqrt(d)
            else:
                scores *= scale
            if mask is not None and mask.dtype != np.bool_:
                scores += mask[rows]
            np.copyto(scores, -np.inf, where=~allowed[rows])
            maxima = scores.max(axis=-1, keepdims=True)
            scores -= np.where(np.isfinite(maxima), maxima, 0)
            np.exp(scores, out=scores)
            sums = scores.sum(axis=-1, keepdims=True)
            # Normalize after contracting with V, rather than building P.
            output[b, h, rows] = np.dot(scores, value) / np.where(sums > 0, sums, 1)
    return output


def run_case(np, case, implementations, seeds, mask_seed, warmups, *, scale=None, stride=None):
    name, shape, kind, causal, zero_fraction = case
    mask = generate_mask(np, *shape[2:4], kind, mask_seed)
    call_options = {"attn_mask": mask, "is_causal": causal}
    if scale is not None:
        call_options["scale"] = scale
    allowed = allowed_positions(np, shape, mask, causal)
    zero_rows = np.flatnonzero(~allowed.any(axis=-1))
    orders = tuple(permutations(implementations))
    trials = []
    paths = set()
    mode = os.environ.get("SDPA_KERNEL", "numpy")

    def record_dispatch(frame, event, result):
        if event != "return" or frame.f_globals.get("__name__") != "candidate":
            return
        name = frame.f_code.co_name
        if name == "_stream_head" or (name == "sdpa" and mode == "numpy" and result is not None):
            paths.add("numpy")
        elif name == "_compress_repeated_rows":
            paths.add("compressed_head" if result else "qk12_shared_round")
        elif name == "_native_stream_head" and mode != "qk12_repeat":
            paths.add(mode)

    if stride is None:
        stride = 2 if name == "stress_strided128" else 1
    for index, seed in enumerate(seeds):
        arrays = generate_inputs(np, seed, shape, zero_fraction, stride)
        supplied = (*arrays, mask) if mask is not None else arrays
        saved = tuple(array.copy() for array in supplied)
        measured = index >= warmups
        order = orders[(index - warmups) % len(orders)]
        times, outputs = {}, {}
        for key in order:
            fn = implementations[key][0]
            if measured:
                start = perf_counter_ns()
                result = fn(*arrays, **call_options)
                times[key] = perf_counter_ns() - start
            elif index == 0 and key == "candidate" and fn.__module__ == "candidate":
                old_profiler = sys.getprofile()
                try:
                    sys.setprofile(record_dispatch)
                    result = fn(*arrays, **call_options)
                finally:
                    sys.setprofile(old_profiler)
            else:
                result = fn(*arrays, **call_options)
            outputs[key] = result
        for actual, original in zip(supplied, saved):
            np.testing.assert_array_equal(actual, original, err_msg=f"{name}: input was modified")
        expected = performance_reference(np, *saved[:3], mask, allowed, scale=scale)
        for key, result in outputs.items():
            try:
                check_output(np, result, expected, zero_rows)
            except AssertionError as error:
                raise AssertionError(f"{name}: {key}, seed={seed}: {error}") from error
        del result, outputs, expected
        if measured:
            trial = {"seed": seed, "order": order, "latency_ns": times}
            if zero_fraction:
                trial["qkv_zero_fractions"] = [1 - np.count_nonzero(a) / a.size for a in arrays]
            trials.append(trial)
    medians = {key: statistics.median(t["latency_ns"][key] for t in trials) for key in implementations}
    speedup = medians["baseline"] / medians["candidate"] if "candidate" in medians else None
    return {
        "case": name, "shape": dict(zip(DIMENSIONS, shape)), "dtype": "float32", "scale": scale,
        "explicit_mask": kind, "is_causal": causal, "mask_seed": mask_seed if kind == "random" else None,
        "allowed_pair_fraction": float(allowed.mean()), "fully_masked_query_indices": zero_rows.tolist(),
        "qkv_zero_probability": zero_fraction, "qkv_feature_stride": stride,
        "baseline_score_bytes": score_bytes(shape), "estimated_working_bytes": memory_estimate(case, stride=stride),
        "checked_every_output": True, "candidate_paths_first_warmup": sorted(paths),
        "warmup_seeds": seeds[:warmups], "trials": trials, "median_ns": medians, "speedup": speedup,
    }


class ChineseHelp(argparse.HelpFormatter):
    def add_usage(self, usage, actions, groups, prefix=None):
        super().add_usage(usage, actions, groups, prefix or "用法：")


def chinese_parser(**kwargs):
    parser = argparse.ArgumentParser(add_help=False, formatter_class=ChineseHelp, **kwargs)
    parser._positionals.title = "位置参数"
    parser._optionals.title = "选项"
    parser.add_argument("-h", "--help", action="help", help="显示帮助并退出")
    return parser


def main():
    parser = chinese_parser(
        prog="bench.cmd",
        description=("用相同输入比较 v00 基线与当前候选版的 SDPA 整调用耗时。"
                     "默认跑 mask_none，使用 1 个 BLAS 线程，每版预热 2 次、计时 7 次。"
                     "结果直接显示在终端，加速比为基线中位耗时除以候选版中位耗时。"),
        epilog="示例：bench.cmd --shape 1 2 64 96 32 16 --mask additive --causal",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--case", action="append", metavar="用例", help="选择预设用例，可重复指定")
    selection.add_argument("--shape", nargs=6, type=int, metavar=DIMENSIONS, help="指定自定义用例的六个正整数维度")
    parser.add_argument("--list-cases", action="store_true", help="列出预设或预览自定义用例，不计时")
    parser.add_argument("--threads", type=int, default=1, metavar="线程数", help="设置两版的 BLAS 线程数（默认 1）")
    mask_names = {"none": "无", "boolean": "布尔", "additive": "加性", "block": "块状布尔", "random": "随机布尔"}
    custom = parser.add_argument_group("自定义用例选项（与 --shape 一起使用）")
    custom.add_argument("--mask", choices=tuple(mask_names), help="无、布尔、加性、块状或随机布尔（默认 none）")
    custom.add_argument("--causal", action="store_true", help="叠加因果条件 j ≤ i")
    custom.add_argument("--scale", type=float, metavar="缩放", help="指定 [-10, 10] 内的缩放（默认 1/√D）")
    custom.add_argument("--zero-fraction", type=float, metavar="概率", help="Q/K/V 元素置零概率 [0, 1]（默认 0）")
    custom.add_argument("--strided", action="store_true", help="让 Q/K/V 的末维步长为 2 个元素")
    args = parser.parse_args()

    stride = None
    if args.shape is not None:
        if any(size < 1 for size in args.shape):
            parser.error("--shape 的六个维度必须是正整数")
        if args.scale is not None and not -10 <= args.scale <= 10:
            parser.error("--scale 必须在 [-10, 10] 内")
        if args.zero_fraction is not None and not 0 <= args.zero_fraction <= 1:
            parser.error("--zero-fraction 必须在 [0, 1] 内")
        stride = 2 if args.strided else 1
        selected = [("custom", tuple(args.shape), args.mask or "none", args.causal, args.zero_fraction or 0)]
    else:
        if args.mask is not None or args.causal or args.scale is not None or args.zero_fraction is not None or args.strided:
            parser.error("自定义用例选项需要 --shape")
        by_name = {case[0]: case for case in CASES + STRESS_CASES}
        default_cases = list(by_name) if args.list_cases else ["mask_none"]
        names = dict.fromkeys(args.case or default_cases)
        unknown = names.keys() - by_name.keys()
        if unknown:
            parser.error(f"未知用例：{', '.join(sorted(unknown))}；可用 --list-cases 查看")
        selected = [by_name[name] for name in names]
    if args.list_cases:
        print("用例 | B,H,Lq,Lk,D,Dv | 掩码 | 估计内存 (GiB)")
        for case in selected:
            name, shape, mask, causal, _ = case
            masking = mask_names[mask]
            if causal:
                masking = "因果" if mask == "none" else f"{masking}+因果"
            estimate = memory_estimate(case, stride=stride or (2 if name == "stress_strided128" else 1))
            print(f"{name} | {','.join(map(str, shape))} | {masking} | {estimate/2**30:.2f}")
        return
    if args.threads < 1:
        parser.error("线程数至少为 1")
    if args.shape is not None:
        print(f"自定义形状：{','.join(map(str, args.shape))}；掩码：{mask_names[args.mask or 'none']}；"
              f"因果：{'是' if args.causal else '否'}；缩放：{args.scale if args.scale is not None else '1/√D'}；"
              f"置零概率：{args.zero_fraction or 0:g}；末维步长：{stride}。", flush=True)

    for name in THREAD_VARS:
        os.environ[name] = str(args.threads)
    import numpy as np
    import baseline
    import candidate

    blas_threads = openblas_thread_limit(np)
    if blas_threads is not None and blas_threads != args.threads:
        parser.error(f"请求 {args.threads} 个线程，OpenBLAS 实际报告 {blas_threads} 个")
    warmups, repeats, root_seed = 2, 7, 20261204
    seeds = [int(child.generate_state(1)[0]) for child in np.random.SeedSequence(root_seed).spawn(warmups + repeats)]
    mask_seed = int(np.random.SeedSequence([root_seed, 1]).generate_state(1)[0])
    implementations = {"baseline": (baseline.sdpa, {}), "candidate": (candidate.sdpa, {})}
    print(f"BLAS 线程数：{args.threads}；每版预热 {warmups} 次，计时 {repeats} 次。", flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        baseline_checks = check_small_inputs(np, baseline.sdpa)
        candidate_checks = check_small_inputs(np, candidate.sdpa)
        print(f"正确性检查通过：v00 基线 {baseline_checks} 项，候选版 {candidate_checks} 项。", flush=True)
        print("用例 | v00 中位耗时 (ms) | 候选版中位耗时 (ms) | 相对 v00 加速", flush=True)
        for case in selected:
            available = available_memory()
            budget = min(available * 0.75, max(0, available - 2 * 2**30)) if available is not None else 2**30
            estimate = memory_estimate(case, stride=stride or (2 if case[0] == "stress_strided128" else 1))
            if estimate > budget:
                parser.error(f"{case[0]} 预计需要 {estimate/2**30:.2f} GiB，预算 {budget/2**30:.2f} GiB，请选择较小的用例")
            result = run_case(np, case, implementations, seeds, mask_seed, warmups, scale=args.scale, stride=stride)
            times = result["median_ns"]
            print(f"{case[0]} | {times['baseline']/1e6:.3f} | {times['candidate']/1e6:.3f} | {result['speedup']:.3f}×", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
