"""Optional AVX2 validation and addition of online FP32/FP64 mask tiles."""

import ctypes
from pathlib import Path
import sys

import numpy as np


def _load_kernels():
    binary = Path(__file__).with_suffix(".dll")
    if sys.platform != "win32" or not binary.is_file():
        return None, None
    from numpy._core import _multiarray_umath

    if not _multiarray_umath.__cpu_features__.get("AVX2"):
        return None, None
    try:
        library = ctypes.CDLL(str(binary.resolve()))
        add, check = library.stream_mask_add, library.stream_mask_check
    except (OSError, AttributeError):
        return None, None
    add.argtypes = (ctypes.c_void_p,) * 2 + (ctypes.c_size_t,) * 11
    add.restype = ctypes.c_int
    check.argtypes = (ctypes.c_void_p,) + (ctypes.c_size_t,) * 8
    check.restype = ctypes.c_int
    return add, check


_ADD, _CHECK = _load_kernels()


def supports(mask, lq, lk):
    return (_ADD is not None and mask.dtype in (np.float32, np.float64)
            and mask.flags.aligned and 2 <= mask.ndim <= 4 and mask.shape[-2:] == (lq, lk)
            and mask.strides[-1] == mask.itemsize and mask.strides[-2] >= lk * mask.itemsize
            and all(s >= 0 and s % mask.itemsize == 0 for s in mask.strides))


def _strides(x):
    sb, sh, sr, _ = x.strides
    w = x.itemsize
    return sb // w, sh // w, sr // w


def add_bias(scores, bias):
    if _ADD(scores.ctypes.data, bias.ctypes.data, bias.itemsize, *bias.shape, *_strides(scores), *_strides(bias)):
        raise ValueError("additive masks allow [-10000, 10000] or negative infinity")


def check_skipped(bias):
    if _CHECK(bias.ctypes.data, bias.itemsize, *bias.shape, *_strides(bias)):
        raise ValueError("additive masks allow [-10000, 10000] or negative infinity")
