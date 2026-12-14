"""Scalar rowwise Q/K clipping and post-attention QKV gating references."""

from __future__ import annotations

import math
from collections.abc import Sequence


def clip_vector_trace(
    vector: Sequence[float], threshold: float, scale: Sequence[float] | None = None
) -> dict[str, list[float] | float]:
    """Apply optional per-channel scale, then clamp row L2 norm to threshold."""
    if not vector or not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("vector must be nonempty and clipping threshold positive")
    if scale is not None and len(scale) != len(vector):
        raise ValueError("clip scale width must match vector")
    if any(not math.isfinite(value) for value in vector) or (
        scale is not None and any(not math.isfinite(value) for value in scale)
    ):
        raise ValueError("clip inputs must be finite")
    scaled = (
        [value * factor for value, factor in zip(vector, scale, strict=False)]
        if scale is not None
        else list(vector)
    )
    norm = math.sqrt(sum(value * value for value in scaled))
    multiplier = min(1.0, threshold / norm) if norm > 0 else 1.0
    return {
        "scaled_input": scaled,
        "norm": norm,
        "output": [value * multiplier for value in scaled],
    }


def qkv_gate_trace(
    attention_output: Sequence[float], gate_projection: Sequence[float]
) -> dict[str, list[float]]:
    """Multiply attention output by sigmoid of the projected QKV gate."""
    if not attention_output or len(attention_output) != len(gate_projection):
        raise ValueError("attention output and QKV gate must have matching nonzero width")
    if any(not math.isfinite(value) for value in (*attention_output, *gate_projection)):
        raise ValueError("QKV gate inputs must be finite")
    sigmoid = [1.0 / (1.0 + math.exp(-value)) for value in gate_projection]
    return {
        "sigmoid_gate": sigmoid,
        "output": [value * gate for value, gate in zip(attention_output, sigmoid, strict=False)],
    }
