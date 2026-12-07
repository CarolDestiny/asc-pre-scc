"""Tiled CPU attention with online softmax and causal/Boolean tile pruning."""

import ctypes
from functools import lru_cache
import os
from pathlib import Path

import numpy as np

from _numpy_sdpa import sdpa as _numpy_sdpa


@lru_cache(maxsize=1)
def _native_library():
    features = np._core._multiarray_umath.__cpu_features__
    if not (features.get("AVX2") and features.get("FMA3")):
        raise RuntimeError("native experiment requires AVX2 and FMA3")
    return ctypes.CDLL(str(Path(__file__).with_name("fused_avx2.dll")))


@lru_cache(maxsize=1)
def _pe_library():
    import atexit
    features = np._core._multiarray_umath.__cpu_features__
    if not (features.get("AVX2") and features.get("FMA3")):
        raise RuntimeError("qk12_pe requires AVX2 and FMA3")
    lib = ctypes.CDLL(str(Path(__file__).with_name("fused_pe.dll")))
    _bind_pe(lib)
    atexit.register(lib.pe_shutdown)
    return lib


def _bind_pe(lib):
    p, i, s, d = ctypes.c_void_p, ctypes.c_int, ctypes.c_ssize_t, ctypes.c_double
    lib.pe_validate.argtypes = [p, ctypes.c_int64, p, p, ctypes.c_int64]
    lib.pe_queries.argtypes = [p, p, p, p, s, s, i, i, d, i, p]
    lib.pe_keys_heads.argtypes = [p, p, p, p, s, s, s, s, i, i, i, i, d, i, p]
    lib.pe_topology.argtypes = [ctypes.POINTER(i), i]
    lib.pe_shutdown.argtypes = []


@lru_cache(maxsize=1)
def _tile_library():
    import atexit
    features = np._core._multiarray_umath.__cpu_features__
    if not (features.get("AVX2") and features.get("FMA3")):
        raise RuntimeError("qk12_pe_tiles requires AVX2 and FMA3")
    lib = ctypes.CDLL(str(Path(__file__).with_name("fused_tiles.dll")))
    p, i, s, d = ctypes.c_void_p, ctypes.c_int, ctypes.c_ssize_t, ctypes.c_double
    lib.pe_tile_square.argtypes = [p, p, p, p, s, i, d, p, ctypes.POINTER(d)]
    _bind_pe(lib)
    atexit.register(lib.pe_shutdown)
    return lib


def _tile_dispatch(q, k, v, mask, causal, factor, output):
    if (not causal or mask is None or mask.dtype != np.bool_ or mask.strides[-1] != 1
            or q.shape != (1, 1, 2048, 64) or k.shape != q.shape or v.shape != q.shape
            or not all(a.flags.c_contiguous for a in (q, k, v))):
        return False
    rc = _tile_library().pe_tile_square(q.ctypes.data, k.ctypes.data, v.ctypes.data,
                                        mask.ctypes.data, mask.strides[-2], q.shape[2],
                                        factor, output.ctypes.data, None)
    if rc < 0:
        raise RuntimeError(f"two-dimensional tile worker failed ({rc})")
    return bool(rc)


@lru_cache(maxsize=8)
def _single_query_checked(lib):
    fn = getattr(lib, 'pe_single_query_checked', None)
    if fn is not None:
        p = ctypes.c_void_p
        fn.argtypes = [p, p, p, p, ctypes.c_ssize_t, ctypes.c_int,
                       ctypes.c_double, ctypes.c_int, p]
    return fn


def _pe_dispatch(q, k, v, mask, causal, factor, output, loader=None):
    """Try the tested native layouts; all rejected calls keep full serial validation."""
    b, h, lq, d = q.shape
    lk = k.shape[2]
    if (d != 64 or v.shape[-1] != 64 or (mask is not None and mask.dtype != np.bool_)
            or not all(a.flags.c_contiguous for a in (q, k, v))
            or max(b*h, lq, lk) >= 2**31 - 32):
        return False
    single = b*h == 1
    by_query = single and lq >= 8 and lq % 8 == 0 and (min(lk, lq) if causal else lk) % 32 == 0
    # A small dense square costs less on the serial fused path than a CV dispatch.
    if loader is _tile_library and by_query and mask is None and not causal and lq * lk <= 256**2:
        return False
    if not (by_query or (single and lq == 1) or (not single and lq <= 32 and lk <= 64)):
        return False
    lib = (_pe_library if loader is None else loader)()
    qp, kp, vp = (a.ctypes.data for a in (q, k, v))
    checked = _single_query_checked(lib) if single and lq == 1 else None
    if single and checked is None:  # older DLLs validate single queries separately
        valid = lib.pe_validate(qp, q.size, kp, vp, k.size)
        if valid < 0:
            raise RuntimeError("P/E input validation worker failed")
        if not valid:
            return False
    mp, strides = (None, (0, 0, 0, 0)) if mask is None else (mask.ctypes.data, mask.strides)
    if checked is not None:
        rc = checked(qp, kp, vp, mp, strides[-1], lk, factor, causal, output.ctypes.data)
    elif by_query:
        rc = lib.pe_queries(qp, kp, vp, mp, *strides[2:], lq, lk, factor, causal, output.ctypes.data)
    else:
        rc = lib.pe_keys_heads(qp, kp, vp, mp, *strides, b, h, lq, lk, factor, causal, output.ctypes.data)
    if rc < 0:
        raise RuntimeError(f"P/E compute worker failed ({rc})")
    return bool(rc)


@lru_cache(maxsize=1)
def _native_head():
    fn = _native_library().fused_head
    ptr = ctypes.c_void_p
    fn.argtypes = [ptr, ptr, ptr, ptr, ctypes.c_ssize_t, ctypes.c_ssize_t,
                   ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_int, ptr]
    fn.restype = None
    return fn


@lru_cache(maxsize=1)
def _compression_kernels():
    library = _native_library()
    fn = library.compressed_head
    ptr = ctypes.c_void_p
    fn.argtypes = [ptr, ptr, ptr, ptr, ctypes.c_int, ctypes.c_double, ptr]
    fn.restype = None
    match = library.mask_period
    match.argtypes = [ptr, ctypes.c_ssize_t, ctypes.c_int, ctypes.c_int]
    match.restype = ctypes.c_int
    return match, fn


def _repeat_plan(mask, lq, lk, causal):
    """Verify a short row period (after an optional empty first row) before packing."""
    # Short heads cannot amortize class detection and several K/V packs.
    if mask is None or mask.strides[1] != 1 or min(lq, lk) < 512:
        return None
    start = int(not mask[0].any())
    rows = mask[start:]
    if mask.shape[1] >= 2**31:
        return None
    match, _ = _compression_kernels()
    period = match(rows.ctypes.data, rows.strides[0], len(rows), rows.shape[1])
    if not period:
        return None
    keys = min(lq, lk) if causal else lk
    patterns = rows[:period, :keys]
    if np.count_nonzero(patterns) > patterns.size * 0.875:
        return None
    classes = []
    for offset, pattern in enumerate(patterns):
        indices = np.flatnonzero(pattern)
        selection = slice(start + offset, lq, period)
        positions = range(selection.start, lq, period)
        # Count visible keys at each original query position, including the diagonal.
        if causal:
            limits = indices.searchsorted(positions, side="right").astype(np.int32)
        else:
            limits = np.full(len(positions), len(indices), dtype=np.int32)
        classes.append((selection, indices, limits))
    return start, classes


def _pack_native_keys(keys):
    groups = keys.reshape(-1, 4, 64).transpose(0, 2, 1)
    return np.ascontiguousarray(groups, dtype=np.float64)


def _compress_repeated_rows(q, k, v, factor, output, plan):
    if plan is None:
        return False
    start, classes = plan
    _, compute = _compression_kernels()
    if start:
        output[0] = 0
    for selection, indices, limits in classes:
        queries = q[selection]
        if not len(indices):
            output[selection] = 0
            continue
        length = (len(indices) + 15) // 16 * 16
        values = np.zeros((length, 64), dtype=np.float32)
        values[:len(indices)] = v[indices]
        key_rows = np.zeros((length, 64), dtype=np.float32)
        key_rows[:len(indices)] = k[indices]
        packed = _pack_native_keys(key_rows)
        query = np.zeros((len(queries) + len(queries) % 2, 64), dtype=np.float64)
        query[:len(queries)] = queries
        result = np.empty((len(queries), 64), dtype=np.float32)
        compute(query.ctypes.data, packed.ctypes.data, values.ctypes.data,
                limits.ctypes.data, len(queries), factor, result.ctypes.data)
        output[selection] = result
    return True


def _native_stream_head(q, k, v, mask, causal, factor, output, kernel_id, plan=None):
    if kernel_id == _NATIVE_MODES["qk12_repeat"]:
        if _compress_repeated_rows(q, k, v, factor, output, plan):
            return
        kernel_id = _NATIVE_MODES["qk12_shared_round"]
    keys = min(len(k), len(q)) if causal else len(k)
    q = np.ascontiguousarray(q, dtype=np.float64)
    packed = _pack_native_keys(k[:keys])
    v = np.ascontiguousarray(v[:keys])
    mask_ptr, strides = (None, (0, 0)) if mask is None else (mask.ctypes.data, mask.strides)
    _native_head()(q.ctypes.data, packed.ctypes.data, v.ctypes.data, mask_ptr, *strides,
                   len(q), keys, factor, causal, kernel_id, output.ctypes.data)


_NATIVE_MODES = {"direct": 0, "winograd3": 1, "direct_skip": 2, "direct16": 3,
                 "direct16_skip": 4, "winograd3_early": 5, "winograd3_early16": 6,
                 "direct16_8chain": 7, "qk12": 8, "qk12_early": 9, "qk12_mask32": 10,
                 "qk12_shared_v": 11, "qk12_shared_round": 12, "qk12_repeat": 13}
_QUERY_BLOCK = 128
_KEY_BLOCK = 256


def _stream_blocks(lq, lk, d, dv, masked, causal):
    # Large dense QK products benefit from a tall BLAS panel. Keep small,
    # masked and causal heads on the existing fine-grained streaming path.
    if masked or causal or min(lq, lk) < 4096 or d < 4096 or dv > 32:
        return _QUERY_BLOCK, _KEY_BLOCK
    key_block = 1024
    # Separate per-head FP64 limits: 512 MiB for Q and 64 MiB for scores.
    # These per-array limits exclude the existing shared FP64 K/V copies.
    rows = min(lq, (512 << 20) // (8 * d), (64 << 20) // (8 * key_block))
    if rows < _QUERY_BLOCK:
        return _QUERY_BLOCK, _KEY_BLOCK
    return rows, key_block


def _stream_head(q, k, v, mask, causal, factor, output):
    lq = len(q)
    lk = min(lq, len(k)) if causal else len(k)
    # Reuse packed keys and values across all query blocks of this head.
    keys = np.ascontiguousarray(k[:lk], dtype=np.float64)
    values = np.ascontiguousarray(v[:lk], dtype=np.float64)
    query_block, key_block = _stream_blocks(lq, lk, q.shape[1], v.shape[1], mask is not None, causal)
    for start in range(0, lq, query_block):
        end = min(start + query_block, lq)
        query = np.ascontiguousarray(q[start:end], dtype=np.float64)
        maximum = np.full((end - start, 1), -np.inf)
        denominator = np.zeros_like(maximum)
        weighted = np.zeros((end - start, v.shape[1]), dtype=np.float64)
        limit = min(end, lk) if causal else lk
        for left in range(0, limit, key_block):
            right = min(left + key_block, limit)
            tile = None if mask is None else mask[start:end, left:right]
            allowed = tile if tile is not None and tile.dtype == np.bool_ else None
            if causal and right > start + 1:
                triangle = np.arange(left, right) <= np.arange(start, end)[:, None]
                allowed = triangle if allowed is None else triangle & allowed
            if allowed is not None and not allowed.any():
                continue

            scores = query @ keys[left:right].T
            scores *= factor
            if tile is not None and tile.dtype != np.bool_:
                np.add(scores, tile, out=scores, dtype=np.float64, casting="unsafe")
            if allowed is not None:
                np.copyto(scores, -np.inf, where=~allowed)

            # Express both the old sums and this tile in units of exp(new max).
            maximum_next = np.maximum(maximum, scores.max(axis=1, keepdims=True))
            # Empty prefixes keep maximum=-inf. A finite subtraction origin
            # gives zero weights even when a row's first visible key comes late.
            origin = np.where(np.isfinite(maximum_next), maximum_next, 0.0)
            scores -= origin
            np.exp(scores, out=scores)
            if left:
                correction = np.exp(maximum - origin)
                weighted *= correction
                denominator *= correction
            weighted += scores @ values[left:right]
            denominator += scores.sum(axis=1, keepdims=True)
            maximum = maximum_next

        denominator[denominator == 0] = 1.0
        np.divide(weighted, denominator, out=output[start:end])


def sdpa(q, k, v, *, attn_mask=None, is_causal=False, scale=None):
    """Return softmax(scale * QK^T + mask) @ V as a float32 NumPy array.

    q: [B, H, Lq, D], k: [B, H, Lk, D], v: [B, H, Lk, Dv], all float32.
    attn_mask broadcasts to [B, H, Lq, Lk]. Boolean True allows attention;
    floating masks add score biases, with -inf blocking an entry.
    is_causal allows key index j <= query index i, also for non-square input.
    scale defaults to 1/sqrt(D). Fully masked rows return exactly zero.
    Inputs are not modified. Intermediates use float64 for numerical stability.
    """
    mode = os.environ.get("SDPA_KERNEL", "numpy")
    if mode in ("native_batch_r4", "native_batch_r5", "native_batch_r5panels", "native_batch_r5windows", "native_batch_final", "native_batch_close"):
        from _native_batch import sdpa as batch_sdpa
        return batch_sdpa(q, k, v, attn_mask=attn_mask, is_causal=is_causal, scale=scale, _dll=mode+'.dll')
    if mode == "native_batch":
        from _native_batch import sdpa as batch_sdpa
        return batch_sdpa(q, k, v, attn_mask=attn_mask, is_causal=is_causal, scale=scale)
    if mode == "numpy":
        return _numpy_sdpa(q, k, v, attn_mask=attn_mask, is_causal=is_causal, scale=scale)

    for name, x in (("q", q), ("k", k), ("v", v)):
        if not isinstance(x, np.ndarray) or x.dtype != np.float32:
            raise TypeError(f"{name} must be a float32 NumPy array")
        if x.ndim != 4 or any(n == 0 for n in x.shape):
            raise ValueError(f"{name} must have four positive dimensions")
    if q.shape[:2] != k.shape[:2] or k.shape[:2] != v.shape[:2]:
        raise ValueError("batch and head dimensions must match")
    if q.shape[-1] != k.shape[-1] or k.shape[-2] != v.shape[-2]:
        raise ValueError("Q/K feature dimensions and K/V sequence lengths must match")
    factor = 1.0 / np.sqrt(q.shape[-1]) if scale is None else float(scale)
    if not np.isfinite(factor) or abs(factor) > 10:
        raise ValueError("scale must be finite and within [-10, 10]")

    mask = None
    if attn_mask is not None:
        mask = np.asarray(attn_mask)
        if mask.dtype != np.bool_:
            if not np.issubdtype(mask.dtype, np.floating):
                raise TypeError("mask must be Boolean or floating point")
            # Check the original mask (including any pruned tail) in chunks.
            for chunk in np.nditer(mask, flags=["external_loop", "buffered", "zerosize_ok"], buffersize=32768):
                if np.any(np.isnan(chunk) | np.isposinf(chunk)):
                    raise ValueError("additive masks allow finite values or negative infinity")
                if np.any((chunk > 1e4) | ((chunk < -1e4) & (chunk != -np.inf))):
                    raise ValueError("finite additive mask values must be within [-10000, 10000]")
        mask = np.broadcast_to(mask, (*q.shape[:-1], k.shape[2]))

    output = None
    if mode in ("qk12_pe", "qk12_pe_tiles", "qk12_pe_cv"):
        output = np.empty((*q.shape[:-1], v.shape[-1]), dtype=np.float32)
        args = (q, k, v, mask, is_causal, factor, output)
        if mode == "qk12_pe_tiles":
            handled = _tile_dispatch(*args)
        elif mode == "qk12_pe_cv":
            handled = _pe_dispatch(*args, loader=_tile_library)
        else:
            handled = _pe_dispatch(*args)
        if handled:
            return output
        mode = "qk12_repeat"
    if mode not in _NATIVE_MODES:
        raise ValueError(f"unknown SDPA_KERNEL: {mode}")
    keys = min(q.shape[2], k.shape[2]) if is_causal else k.shape[2]
    native = (q.shape[-1] == v.shape[-1] == 64
              and q.shape[2] % 8 == 0 and keys % 32 == 0
              and max(q.shape[2], keys) < 2**31 - 32
              and (mask is None or mask.dtype == np.bool_))
    # Restrict experimental reassociation to the benchmark's numeric domain.
    check_range = native
    for name, array in (("q", q), ("k", k), ("v", v)):
        if check_range:
            low, high = array.min(), array.max()
            finite = np.isfinite(low) and np.isfinite(high)
            native = native and low >= -10 and high <= 10
        else:
            finite = np.isfinite(array).all()
        if not finite:
            raise ValueError(f"{name} values must be finite")
    if output is None:
        output = np.empty((*q.shape[:-1], v.shape[-1]), dtype=np.float32)
    if mask is not None and all(s == 0 for s in mask.strides):
        value = mask[0, 0, 0, 0]
        if (mask.dtype == np.bool_ and not value) or value == -np.inf:
            output.fill(0)
            return output
    plans = {}
    share_plans = mask is not None and any(
        size > 1 and stride == 0 for size, stride in zip(mask.shape[:2], mask.strides[:2])
    )
    for b, h in np.ndindex(q.shape[:2]):
        head_mask = None if mask is None else mask[b, h]
        if native:
            plan = None
            if mode == "qk12_repeat" and head_mask is not None:
                if share_plans:
                    address = head_mask.ctypes.data
                    if address not in plans:
                        plans[address] = _repeat_plan(head_mask, len(q[b, h]), len(k[b, h]), is_causal)
                    plan = plans[address]
                else:
                    plan = _repeat_plan(head_mask, len(q[b, h]), len(k[b, h]), is_causal)
            _native_stream_head(q[b, h], k[b, h], v[b, h], head_mask, is_causal,
                                factor, output[b, h], _NATIVE_MODES[mode], plan)
        else:
            _stream_head(q[b, h], k[b, h], v[b, h], head_mask, is_causal, factor, output[b, h])
    return output
