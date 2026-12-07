"""Standalone copy of the mask application in 1/baseline.py."""

import numpy as np


def apply_mask(scores, *, attn_mask=None, is_causal=False):
    """Apply masks to scaled FP64 scores shaped (B, H, Lq, Lk).

    Neither input is modified. With no masks, return the original scores.
    """
    if attn_mask is not None:
        mask = np.asarray(attn_mask)
        if mask.dtype == np.bool_:
            scores = np.where(np.broadcast_to(mask, scores.shape), scores, -np.inf)
        elif np.issubdtype(mask.dtype, np.floating):
            # Validate each zero-stride axis once, even for an already broadcast
            # view. Bound scratch for arbitrary strided / byte-swapped inputs.
            compact = mask[tuple(slice(0, 1) if s == 0 else slice(None) for s in mask.strides)]
            for x in np.nditer(compact, flags=['external_loop', 'buffered', 'zerosize_ok'],
                               order='K', buffersize=32768):
                high = x.max()
                if not high < np.inf:  # max propagates NaN
                    raise ValueError("additive masks allow finite values or negative infinity")
                if high > 1e4 or np.any((x < -1e4) & (x != -np.inf)):
                    raise ValueError("finite additive mask values must be within [-10000, 10000]")
            # Let the ufunc widen as it adds; don't materialize a broadcast FP64 mask.
            scores = np.add(scores, np.broadcast_to(mask, scores.shape), dtype=np.float64)
        else:
            raise TypeError("mask must be Boolean or floating point")
    if is_causal:
        lq, lk = scores.shape[-2:]
        allowed = np.arange(lk)[None, :] <= np.arange(lq)[:, None]
        scores = np.where(allowed, scores, -np.inf)
    return scores
