"""Optional Windows AVX2 backend for the online FP64 score workspace."""

import ctypes
from pathlib import Path
import sys

import numpy as np

# Leave small tiles on NumPy to avoid the fixed Python-to-native call cost.
_MIN_ELEMENTS = 8192


def _load_kernel():
    binary = Path(__file__).with_name("_sleef_exp.dll")
    if sys.platform != "win32" or not binary.is_file():
        return None
    # Query the features available to this Python process before loading AVX2 code.
    from numpy._core import _multiarray_umath

    features = _multiarray_umath.__cpu_features__
    if not (features.get("AVX2") and features.get("FMA3")):
        return None
    try:
        kernel = ctypes.CDLL(str(binary.resolve())).sleef_exp_tile
    except (OSError, AttributeError):
        return None
    kernel.argtypes = (ctypes.c_void_p,) + (ctypes.c_size_t,) * 7
    kernel.restype = None
    return kernel


_KERNEL = _load_kernel()


def score_exp(scores):
    # Online score views have a contiguous last axis and positive outer strides.
    # Pass their actual strides because the last key block can be narrower.
    if _KERNEL is None or scores.size < _MIN_ELEMENTS:
        np.exp(scores, out=scores)
        return
    sb, sh, sr, _ = scores.strides
    _KERNEL(scores.ctypes.data, *scores.shape, sb // 8, sh // 8, sr // 8)
