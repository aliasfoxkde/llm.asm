"""Synthetic source-pinned Q/K-to-attention-output residual slice."""

from __future__ import annotations

import math
from collections.abc import Sequence

from inkling_attention_reference import one_head_attention_trace
from inkling_clip_gate_reference import clip_vector_trace, qkv_gate_trace
from inkling_conv_reference import causal_conv1d_trace


STAGE_ORDER = ["q_clip", "k_clip", "attention", "qkv_gate", "output_projection", "post_convolution", "residual"]


def attention_residual_slice(residual: Sequence[float], q_projection: Sequence[float],
                             q_scale: Sequence[float] | None, q_threshold: float,
                             key_projections: Sequence[Sequence[float]], k_threshold: float,
                             values: Sequence[Sequence[float]], relative_query: Sequence[float],
                             relative_bias_by_key: Sequence[Sequence[float]], sink_logit: float,
                             gate_projection: Sequence[float], output_projection_scale: float,
                             history: Sequence[float], kernel: Sequence[float],
                             block_boundary: bool) -> dict:
    """Execute one scalar query and preserve explicit post-convolution state."""
    if not residual or len(residual) != 1 or len(q_projection) != 1:
        raise ValueError("synthetic slice requires one residual and one query channel")
    if len(key_projections) != len(values) or not key_projections:
        raise ValueError("key and value rows must be nonempty and aligned")
    if any(len(row) != 1 for row in key_projections):
        raise ValueError("synthetic slice requires one channel per key")
    if not isinstance(block_boundary, bool):
        raise ValueError("block_boundary must be boolean")
    if not math.isfinite(output_projection_scale) or not math.isfinite(sink_logit):
        raise ValueError("projection scale and sink logit must be finite")

    q_clip = clip_vector_trace(q_projection, q_threshold, q_scale)
    k_clips = [clip_vector_trace(row, k_threshold) for row in key_projections]
    clipped_keys = [[trace["output"][0]] for trace in k_clips]
    attention = one_head_attention_trace(
        q_clip["output"], clipped_keys, values, relative_query,
        relative_bias_by_key, sink_logit,
    )
    gate = qkv_gate_trace(attention["output"], gate_projection)
    projected = [value * output_projection_scale for value in gate["output"]]
    post_conv = causal_conv1d_trace(history, projected, kernel, None)
    output = post_conv["output"] if block_boundary else [
        original + update for original, update in zip(residual, post_conv["output"])
    ]
    blocks_after = [list(residual)] if block_boundary else []
    return {
        "stage_order": list(STAGE_ORDER),
        "q_clip": q_clip,
        "k_clips": k_clips,
        "attention": attention,
        "qkv_gate": gate,
        "projected_attention": projected,
        "post_convolution": post_conv,
        "block_boundary": block_boundary,
        "blocks_after": blocks_after,
        "output": output,
    }
