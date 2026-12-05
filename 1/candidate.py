"""CPU attention with in-place scores and causal key-tail pruning."""

import numpy as np


def sdpa(q, k, v, *, attn_mask=None, is_causal=False, scale=None):
    """Return softmax(scale * QK^T + mask) @ V as a float32 NumPy array.

    q: [B, H, Lq, D], k: [B, H, Lk, D], v: [B, H, Lk, Dv], all float32.
    attn_mask broadcasts to [B, H, Lq, Lk]. Boolean True allows attention;
    floating masks add score biases, with -inf blocking an entry.
    is_causal allows key index j <= query index i, also for non-square input.
    scale defaults to 1/sqrt(D). Fully masked rows return exactly zero.
    Inputs are not modified. Intermediates use float64 for numerical stability.
    """
    for name, x in (("q", q), ("k", k), ("v", v)):
        if not isinstance(x, np.ndarray) or x.dtype != np.float32:
            raise TypeError(f"{name} must be a float32 NumPy array")
        if x.ndim != 4 or any(n == 0 for n in x.shape):
            raise ValueError(f"{name} must have four positive dimensions")
        if not np.isfinite(x).all():
            raise ValueError(f"{name} values must be finite")
    if q.shape[:2] != k.shape[:2] or k.shape[:2] != v.shape[:2]:
        raise ValueError("batch and head dimensions must match")
    if q.shape[-1] != k.shape[-1] or k.shape[-2] != v.shape[-2]:
        raise ValueError("Q/K feature dimensions and K/V sequence lengths must match")
    factor = 1.0 / np.sqrt(q.shape[-1]) if scale is None else float(scale)
    if not np.isfinite(factor) or abs(factor) > 10:
        raise ValueError("scale must be finite and within [-10, 10]")
    lq, lk = q.shape[-2], k.shape[-2]
    kept_keys = min(lq, lk) if is_causal else lk
    if kept_keys < lk:
        # The last query is at lq - 1, so no query can attend to j >= lq.
        k = k[..., :kept_keys, :]
        v = v[..., :kept_keys, :]

    # Keep float64 scores to distinguish large, nearly tied logits.
    scores = np.matmul(q.astype(np.float64), np.swapaxes(k.astype(np.float64), -1, -2))
    scores *= factor
    if attn_mask is not None:
        mask = np.asarray(attn_mask)
        if mask.dtype != np.bool_:
            if not np.issubdtype(mask.dtype, np.floating):
                raise TypeError("mask must be Boolean or floating point")
            if np.any(np.isnan(mask) | np.isposinf(mask)):
                raise ValueError("additive masks allow finite values or negative infinity")
            if np.any(np.abs(mask[np.isfinite(mask)]) > 1e4):
                raise ValueError("finite additive mask values must be within [-10000, 10000]")
        if kept_keys < lk:
            # Validate against the original shape before clipping the mask.
            np.broadcast_to(mask, (*scores.shape[:-1], lk))
            if mask.ndim and mask.shape[-1] != 1:
                mask = mask[..., :kept_keys]
        if mask.dtype == np.bool_:
            np.copyto(scores, -np.inf, where=np.broadcast_to(~mask, scores.shape))
        else:
            # Cast to float64 inside the ufunc, as in the baseline, without
            # materializing a full copy of the broadcast mask.
            np.add(scores, np.broadcast_to(mask, scores.shape), out=scores,
                   dtype=np.float64, casting="unsafe")
    if is_causal:
        blocked = np.arange(kept_keys)[None, :] > np.arange(lq)[:, None]
        np.copyto(scores, -np.inf, where=blocked)
    row_max = np.max(scores, axis=-1, keepdims=True)
    safe_max = np.where(np.isfinite(row_max), row_max, 0.0)
    scores -= safe_max
    np.exp(scores, out=scores)
    denominator = np.sum(scores, axis=-1, keepdims=True)
    # Fully masked rows contract to zero; dividing by 1 preserves that zero.
    denominator[denominator == 0] = 1.0
    # Each row shares one denominator. Normalize Dv outputs, not Lk weights.
    output = np.matmul(scores, v)
    output /= denominator
    return output.astype(np.float32, copy=False)
