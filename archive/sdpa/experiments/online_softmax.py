"""FP64 tiled QK with online Softmax and weighted V, derived from v04."""

import numpy as np

KEY_BLOCK = 256
SCORE_WORKSPACE_BYTES = 4 << 20


def sdpa(q, k, v, *, attn_mask=None, is_causal=False, scale=None):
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

    b, h, lq, _ = q.shape
    lk, dv = v.shape[-2:]
    kept = min(lq, lk) if is_causal else lk
    mask = None
    if attn_mask is not None:
        mask = np.asarray(attn_mask)
        if mask.dtype != np.bool_:
            if not np.issubdtype(mask.dtype, np.floating):
                raise TypeError("mask must be Boolean or floating point")
            if np.any(np.isnan(mask) | np.isposinf(mask)):
                raise ValueError("additive masks allow finite values or negative infinity")
            if np.any(np.abs(mask[np.isfinite(mask)]) > 1e4):
                raise ValueError("finite additive mask values must be within [-10000, 10000]")
        # Validate against the full key length, including any discarded tail.
        mask = np.broadcast_to(mask, (b, h, lq, lk))

    query = q.astype(np.float64)
    key_t = k[..., :kept, :].astype(np.float64).swapaxes(-1, -2)
    value = v[..., :kept, :].astype(np.float64)
    output = np.empty((b, h, lq, dv), dtype=np.float32)
    key_block = min(KEY_BLOCK, kept)
    # Cap just the score workspace when possible; one row across B/H is the minimum.
    query_block = min(lq, max(1, SCORE_WORKSPACE_BYTES // (8 * b * h * key_block)))
    workspace = np.empty((b, h, query_block, key_block), dtype=np.float64)
    numerator_buffer = np.empty((b, h, query_block, dv), dtype=np.float64)
    contribution_buffer = np.empty_like(numerator_buffer) if kept > key_block else None
    if is_causal:
        positions = np.arange(max(lq, kept))

    for qi in range(0, lq, query_block):
        qj = min(qi + query_block, lq)
        rows = qj - qi
        q_panel = query[..., qi:qj, :]
        numerator = numerator_buffer[..., :rows, :]
        # Skip future K blocks for the whole panel. Mask the diagonal within blocks.
        last_key = min(kept, qj) if is_causal else kept
        for ki in range(0, last_key, key_block):
            kj = min(ki + key_block, last_key)
            scores = workspace[..., :rows, :kj - ki]
            np.matmul(q_panel, key_t[..., ki:kj], out=scores)
            scores *= factor
            if mask is not None:
                bias = mask[..., qi:qj, ki:kj]
                if bias.dtype == np.bool_:
                    np.copyto(scores, -np.inf, where=~bias)
                else:
                    np.add(scores, bias, out=scores, dtype=np.float64, casting="unsafe")
            if is_causal and kj > qi + 1:
                blocked = positions[None, ki:kj] > positions[qi:qj, None]
                np.copyto(scores, -np.inf, where=blocked)

            new_max = scores.max(axis=-1, keepdims=True)
            if ki:
                np.maximum(running_max, new_max, out=new_max)
            # An all-masked prefix uses 0 only as the subtraction base.
            # Its stored max stays -inf and its numerator and denominator stay zero.
            safe_max = np.where(np.isfinite(new_max), new_max, 0.0)
            scores -= safe_max
            np.exp(scores, out=scores)
            block_sum = scores.sum(axis=-1, keepdims=True)
            if ki:
                running_max -= safe_max
                np.exp(running_max, out=running_max)
                denominator *= running_max
                denominator += block_sum
                numerator *= running_max
                contribution = contribution_buffer[..., :rows, :]
                np.matmul(scores, value[..., ki:kj, :], out=contribution)
                numerator += contribution
            else:
                denominator = block_sum
                np.matmul(scores, value[..., ki:kj, :], out=numerator)
            running_max = new_max

        denominator[denominator == 0] = 1.0
        numerator /= denominator
        output[..., qi:qj, :] = numerator
    return output
