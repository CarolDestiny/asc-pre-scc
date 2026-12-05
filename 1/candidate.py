"""CPU attention with dense and blockwise online Softmax paths."""

import numpy as np
from _sleef_exp import score_exp
import _streaming_mask

_ONLINE_THRESHOLD_BYTES = 16 << 20
_KEY_BLOCK = 256
_SCORE_WORKSPACE_BYTES = 4 << 20
_KEY_PRUNE_MIN_BLOCKED_PERCENT = 20


def _validated_mask(attn_mask):
    mask = np.asarray(attn_mask)
    if mask.dtype != np.bool_:
        if not np.issubdtype(mask.dtype, np.floating):
            raise TypeError("mask must be Boolean or floating point")
        upper = mask.max(initial=0)
        if not np.isfinite(upper):
            raise ValueError("additive masks allow finite values or negative infinity")
        # Exclude -inf from the lower bound without gathering the finite values.
        if upper > 1e4 or mask.min(where=mask != -np.inf, initial=0) < -1e4:
            raise ValueError("finite additive mask values must be within [-10000, 10000]")
    return mask


def _online_block_sizes(b, h, lq, kept_keys, is_causal=False):
    key_block = min(_KEY_BLOCK, kept_keys, max(1, _SCORE_WORKSPACE_BYTES // (8 * b * h)))
    query_block = min(lq, max(1, _SCORE_WORKSPACE_BYTES // (8 * b * h * key_block)))
    if is_causal and 1024 <= kept_keys <= query_block:
        # The first panel currently reaches every retained key. Split the
        # causal prefix in half without touching layouts that already prune it.
        query_block = (kept_keys + 1) // 2
    return query_block, key_block


def _scaled_qk(q, k, factor):
    # Q and K have the same B, H and D. Fold scaling into the shorter cast.
    if q.shape[-2] <= k.shape[-2]:
        return np.multiply(q, factor, dtype=np.float64), k.astype(np.float64)
    return q.astype(np.float64), np.multiply(k, factor, dtype=np.float64)


def _online_sdpa(q, k, v, mask, factor, is_causal, streamed=False):
    b, h, lq, _ = q.shape
    kept_keys, dv = v.shape[-2:]
    query, key = _scaled_qk(q, k, factor)
    key_t = key.swapaxes(-1, -2)
    value = v.astype(np.float64)
    output = np.empty((b, h, lq, dv), dtype=np.float32)
    query_block, key_block = _online_block_sizes(b, h, lq, kept_keys, is_causal)
    workspace = np.empty((b, h, query_block, key_block), dtype=np.float64)
    numerator_buffer = np.empty((b, h, query_block, dv), dtype=np.float64)
    contribution_buffer = np.empty_like(numerator_buffer) if kept_keys > key_block else None
    if is_causal:
        positions = np.arange(max(lq, kept_keys))
    shared_boolean = (is_causal and mask is not None and mask.dtype == np.bool_
                      and mask.strides[:2] == (0, 0))

    for qi in range(0, lq, query_block):
        qj = min(qi + query_block, lq)
        rows = qj - qi
        q_panel = query[..., qi:qj, :]
        numerator = numerator_buffer[..., :rows, :]
        # No row in this query panel can see keys at or beyond qj.
        last_key = min(kept_keys, qj) if is_causal else kept_keys
        for ki in range(0, last_key, key_block):
            kj = min(ki + key_block, last_key)
            scores = workspace[..., :rows, :kj - ki]
            np.matmul(q_panel, key_t[..., ki:kj], out=scores)
            causal_overlap = is_causal and kj > qi + 1
            if shared_boolean and causal_overlap:
                blocked = positions[None, ki:kj] > positions[qi:qj, None]
                blocked |= ~mask[0, 0, qi:qj, ki:kj]
                np.copyto(scores, -np.inf, where=blocked)
            else:
                if mask is not None:
                    bias = mask[..., qi:qj, ki:kj]
                    if bias.dtype == np.bool_:
                        np.copyto(scores, -np.inf, where=~bias)
                    elif streamed:
                        _streaming_mask.add_bias(scores, bias)
                    else:
                        np.add(scores, bias, out=scores, dtype=np.float64, casting="unsafe")
                if causal_overlap:
                    blocked = positions[None, ki:kj] > positions[qi:qj, None]
                    np.copyto(scores, -np.inf, where=blocked)

            new_max = scores.max(axis=-1, keepdims=True)
            if ki:
                np.maximum(running_max, new_max, out=new_max)
            # An empty prefix keeps max=-inf and both sums zero. Use a finite
            # subtraction base to avoid -inf - (-inf) for these rows.
            safe_max = np.where(np.isfinite(new_max), new_max, 0.0)
            scores -= safe_max
            score_exp(scores)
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

        if streamed and last_key < mask.shape[-1]:
            # Validate the suffix omitted by panel pruning and global causal cropping.
            _streaming_mask.check_skipped(mask[..., qi:qj, last_key:])
        denominator[denominator == 0] = 1.0
        numerator /= denominator
        output[..., qi:qj, :] = numerator
    return output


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

    b, h = q.shape[:2]
    # Try key compaction only on sufficiently large, noncausal calls. Require
    # true broadcasting, rather than scanning per-query masks for equality.
    if attn_mask is not None and not is_causal and lq >= 64 and lk >= 256 and lq * lk >= 65536:
        attn_mask = np.asarray(attn_mask)
        if (attn_mask.dtype == np.bool_ and 1 <= attn_mask.ndim <= 4 and attn_mask.shape[-1] == lk
                and all(size == 1 or (size == extent and stride == 0)
                        for size, stride, extent in zip(reversed(attn_mask.shape[:-1]),
                                                        reversed(attn_mask.strides[:-1]), (lq, h, b)))):
            key_mask = attn_mask[(0,) * (attn_mask.ndim - 1)]
            kept = np.count_nonzero(key_mask)
            if kept == 0:
                return np.zeros((b, h, lq, v.shape[-1]), dtype=np.float32)
            if 100 * (lk - kept) >= _KEY_PRUNE_MIN_BLOCKED_PERCENT * lk:
                indices = np.flatnonzero(key_mask)
                k = k[..., indices, :]
                v = v[..., indices, :]
                lk = kept_keys = kept
                attn_mask = None

    if 8 * b * h * lq * kept_keys >= _ONLINE_THRESHOLD_BYTES:
        mask, streamed = None, False
        if attn_mask is not None:
            mask = np.asarray(attn_mask)
            streamed = _streaming_mask.supports(mask, lq, lk)
            if streamed:
                # Keep the full key axis so omitted causal keys are checked too.
                mask = np.broadcast_to(mask, (b, h, lq, lk))
            else:
                mask = _validated_mask(mask)
                mask = np.broadcast_to(mask, (b, h, lq, lk))[..., :kept_keys]
        return _online_sdpa(q, k, v, mask, factor, is_causal, streamed)

    # Keep float64 scores to distinguish large, nearly tied logits.
    scores = np.matmul(q.astype(np.float64), np.swapaxes(k.astype(np.float64), -1, -2))
    scores *= factor
    if attn_mask is not None:
        mask = _validated_mask(attn_mask)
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
