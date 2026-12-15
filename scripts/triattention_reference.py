"""Small NumPy reference for TriAttention scoring and KV selection.

This is a correctness oracle for research and tests, not an inference implementation.
It intentionally favors clarity and explicit shape validation over performance.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

DEFAULT_FUTURE_OFFSETS = tuple(2**i for i in range(17))


@dataclass(frozen=True)
class CompactedKV:
    keys: np.ndarray
    values: np.ndarray
    absolute_positions: np.ndarray


def _as_float_array(name: str, value: np.ndarray, ndim: int | None = None) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if ndim is not None and arr.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions; got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _split_complex_pairs(keys_rot: np.ndarray, rope_style: str) -> tuple[np.ndarray, np.ndarray]:
    if keys_rot.ndim != 3:
        raise ValueError("keys_rot must have shape [num_kv_heads, seq_len, head_dim]")
    head_dim = keys_rot.shape[-1]
    if head_dim <= 0 or head_dim % 2:
        raise ValueError(f"head_dim must be positive and even; got {head_dim}")
    half = head_dim // 2
    if rope_style == "half":
        return keys_rot[..., :half], keys_rot[..., half:]
    if rope_style == "interleaved":
        pairs = keys_rot.reshape(*keys_rot.shape[:-1], half, 2)
        return pairs[..., 0], pairs[..., 1]
    raise ValueError("rope_style must be 'half' or 'interleaved'")


def score_query_heads(
    keys_rot: np.ndarray,
    q_mean_real: np.ndarray,
    q_mean_imag: np.ndarray,
    q_abs_mean: np.ndarray,
    omega: np.ndarray,
    *,
    absolute_position: int,
    offsets: Iterable[int] = DEFAULT_FUTURE_OFFSETS,
    freq_scale: np.ndarray | float = 1.0,
    rope_style: str = "half",
    offset_aggregation: str = "mean",
) -> np.ndarray:
    """Score each query head against each KV-head cache.

    Args:
        keys_rot: Post-RoPE keys [num_kv_heads, seq_len, head_dim].
        q_mean_real/q_mean_imag/q_abs_mean: Per-query-head statistics [num_q_heads, F].
        omega: RoPE angular frequency per complex pair [F].
        absolute_position: Absolute position of the last committed token/query frontier.
        offsets: Future query offsets; paper default is powers of two from 1 to 65536.
        freq_scale: Positive per-frequency scaling, scalar or [F]. Trig uses scale**2.
        rope_style: 'half' for Qwen/NeoX split-half layout; 'interleaved' otherwise.
        offset_aggregation: 'mean' (paper) or 'max' across future offsets.

    Returns:
        Float64 scores [num_query_heads, num_kv_heads, seq_len].

    This computes the expected attention-logit approximation from calibrated Q centers.
    It does not perform GQA normalization/aggregation or token selection.
    """
    keys = _as_float_array("keys_rot", keys_rot, 3)
    qr = _as_float_array("q_mean_real", q_mean_real, 2)
    qi = _as_float_array("q_mean_imag", q_mean_imag, 2)
    qa = _as_float_array("q_abs_mean", q_abs_mean, 2)
    om = _as_float_array("omega", omega, 1)
    kr, ki = _split_complex_pairs(keys, rope_style)

    n_kv, seq_len, freq_count = kr.shape
    if qr.shape != qi.shape or qr.shape != qa.shape:
        raise ValueError("q_mean_real, q_mean_imag, and q_abs_mean must have identical shapes")
    if qr.shape[1] != freq_count or om.shape[0] != freq_count:
        raise ValueError("query statistics, omega, and key head_dim frequency counts must match")
    if qr.shape[0] == 0 or n_kv == 0 or seq_len == 0:
        raise ValueError("query heads, KV heads, and sequence length must be non-zero")
    if not isinstance(absolute_position, (int, np.integer)) or absolute_position < 0:
        raise ValueError("absolute_position must be a non-negative integer")
    future_offsets = tuple(int(x) for x in offsets)
    if not future_offsets or any(x < 0 for x in future_offsets):
        raise ValueError("offsets must be a non-empty iterable of non-negative integers")
    if offset_aggregation not in {"mean", "max"}:
        raise ValueError("offset_aggregation must be 'mean' or 'max'")

    scale = np.asarray(freq_scale, dtype=np.float64)
    if scale.ndim == 0:
        scale = np.full(freq_count, float(scale), dtype=np.float64)
    if scale.shape != (freq_count,) or np.any(scale < 0) or not np.all(np.isfinite(scale)):
        raise ValueError("freq_scale must be a finite non-negative scalar or shape [F]")

    # Complex product Q_mean * conj(K_rot); K's absolute RoPE position is baked in.
    prod_real = qr[:, None, None, :] * kr[None, :, :, :] + qi[:, None, None, :] * ki[None, :, :, :]
    prod_imag = qi[:, None, None, :] * kr[None, :, :, :] - qr[:, None, None, :] * ki[None, :, :, :]
    key_norm = np.sqrt(kr * kr + ki * ki)
    q_center_norm = np.sqrt(qr * qr + qi * qi)

    trig_scale_sq = (scale * scale)[None, None, None, :]
    trig_coef_real = prod_real * trig_scale_sq
    trig_coef_imag = prod_imag * trig_scale_sq
    norm_coef = (
        (qa - q_center_norm)[:, None, None, :]
        * key_norm[None, :, :, :]
        * scale[None, None, None, :]
    )
    norm_score = np.sum(norm_coef, axis=-1)

    offset_scores = []
    for delta in future_offsets:
        phase = (int(absolute_position) + delta) * om
        cos_phase = np.cos(phase)
        sin_phase = np.sin(phase)
        trig = np.sum(
            trig_coef_real * cos_phase[None, None, None, :]
            - trig_coef_imag * sin_phase[None, None, None, :],
            axis=-1,
        )
        offset_scores.append(trig + norm_score)
    stacked = np.stack(offset_scores, axis=0)
    if offset_aggregation == "mean":
        return np.asarray(np.mean(stacked, axis=0))
    return np.asarray(np.max(stacked, axis=0))


def aggregate_gqa_scores(
    per_query_scores: np.ndarray,
    *,
    num_kv_heads: int,
    aggregation: str = "max",
    epsilon: float = 1e-12,
) -> np.ndarray:
    """Normalize each query head's scores, then aggregate within GQA groups.

    Query heads are assumed to be arranged contiguously by KV head, as in
    standard grouped-query attention. The output is [num_kv_heads, seq_len].
    """
    scores = _as_float_array("per_query_scores", per_query_scores, 3)
    n_q, actual_kv, seq_len = scores.shape
    if num_kv_heads <= 0 or actual_kv != num_kv_heads or n_q % num_kv_heads:
        raise ValueError(
            "query score shape must be [num_query_heads, num_kv_heads, seq_len] "
            "with divisible GQA groups"
        )
    if aggregation not in {"max", "mean"}:
        raise ValueError("aggregation must be 'max' or 'mean'")
    group_size = n_q // num_kv_heads

    # Normalize each query head across the candidate token axis.
    mean = scores.mean(axis=-1, keepdims=True)
    std = scores.std(axis=-1, keepdims=True)
    normalized = np.divide(
        scores - mean,
        std,
        out=np.zeros_like(scores),
        where=std > epsilon,
    )
    grouped = normalized.reshape(num_kv_heads, group_size, num_kv_heads, seq_len)
    # Only the Q-head group belonging to each KV head is used.
    diagonal_groups = np.stack(
        [grouped[kv, :, kv, :] for kv in range(num_kv_heads)],
        axis=0,
    )
    if aggregation == "max":
        return np.asarray(np.max(diagonal_groups, axis=1))
    return np.asarray(np.mean(diagonal_groups, axis=1))


def select_keep_indices(
    scores: np.ndarray,
    *,
    budget: int,
    protected_prefix: int = 0,
    window_size: int = 128,
) -> np.ndarray:
    """Select a chronological, stable top-budget set for each KV head.

    budget is a per-KV-head retained-token budget. The protected prefix and
    trailing window are unioned; budget must be large enough to preserve both.
    Ties are resolved in favor of lower original token indices.
    """
    values = _as_float_array("scores", scores)
    was_1d = values.ndim == 1
    if was_1d:
        values = values[None, :]
    if values.ndim != 2:
        raise ValueError("scores must have shape [seq_len] or [num_kv_heads, seq_len]")
    _, seq_len = values.shape
    if not (0 <= protected_prefix <= seq_len):
        raise ValueError("protected_prefix must be within [0, seq_len]")
    if not (0 <= window_size <= seq_len):
        raise ValueError("window_size must be within [0, seq_len]")
    if not (1 <= budget <= seq_len):
        raise ValueError("budget must be within [1, seq_len]")

    recent_start = seq_len - window_size
    protected = set(range(protected_prefix)) | set(range(recent_start, seq_len))
    if len(protected) > budget:
        raise ValueError(
            f"budget {budget} cannot preserve {len(protected)} protected tokens "
            f"(prefix={protected_prefix}, window={window_size})"
        )
    protected_arr = np.fromiter(sorted(protected), dtype=np.int64, count=len(protected))
    chosen = []
    for head_scores in values:
        remaining = budget - protected_arr.size
        candidates = np.array(
            [i for i in range(seq_len) if i not in protected],
            dtype=np.int64,
        )
        if remaining > 0:
            # lexsort's last key is primary: descending score, then ascending index.
            order = np.lexsort((candidates, -head_scores[candidates]))
            selected = candidates[order[:remaining]]
            keep = np.sort(np.concatenate((protected_arr, selected)))
        else:
            keep = protected_arr.copy()
        chosen.append(keep)
    result = np.stack(chosen, axis=0)
    return result[0] if was_1d else result


def compact_kv_reference(
    keys: np.ndarray,
    values: np.ndarray,
    keep_indices: np.ndarray,
    *,
    absolute_positions: np.ndarray | None = None,
) -> CompactedKV:
    """Reference compact-to-prefix operation retaining original RoPE positions."""
    k = _as_float_array("keys", keys, 3)
    v = _as_float_array("values", values, 3)
    keep = np.asarray(keep_indices, dtype=np.int64)
    if k.shape != v.shape:
        raise ValueError("keys and values must have identical [heads, seq_len, head_dim] shapes")
    if keep.ndim != 1 or keep.size == 0:
        raise ValueError("keep_indices must be a non-empty one-dimensional array")
    if np.any(keep < 0) or np.any(keep >= k.shape[1]) or np.unique(keep).size != keep.size:
        raise ValueError("keep_indices must be unique indices within the cache sequence")
    if absolute_positions is None:
        positions = np.arange(k.shape[1], dtype=np.int64)
    else:
        positions = np.asarray(absolute_positions, dtype=np.int64)
        if positions.shape != (k.shape[1],) or np.any(positions < 0):
            raise ValueError("absolute_positions must have shape [seq_len] and be non-negative")
    keep = np.sort(keep)
    return CompactedKV(
        keys=k[:, keep, :].copy(),
        values=v[:, keep, :].copy(),
        absolute_positions=positions[keep].copy(),
    )
