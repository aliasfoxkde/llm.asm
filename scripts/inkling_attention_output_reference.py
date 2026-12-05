"""Synthetic attention output, post-convolution state and block residual reference."""

from __future__ import annotations

from collections.abc import Sequence

from inkling_clip_gate_reference import qkv_gate_trace
from inkling_conv_reference import causal_conv1d_trace


def attention_output_residual_trace(residual_stream: Sequence[float], attention_output: Sequence[float],
                                    gate_projection: Sequence[float], output_projection_scale: float,
                                    history: Sequence[float], kernel: Sequence[float],
                                    block_boundary: bool) -> dict:
    """Apply QKV sigmoid gate, scalar output projection, post-conv, then block residual rule."""
    if len(residual_stream) != len(attention_output) or not residual_stream:
        raise ValueError("residual and attention sequences must have matching nonzero length")
    if len(gate_projection) != len(attention_output):
        raise ValueError("gate projection width must match attention sequence")
    if not isinstance(block_boundary, bool):
        raise ValueError("block_boundary must be boolean")
    gated = qkv_gate_trace(attention_output, gate_projection)
    projected = [value * output_projection_scale for value in gated["output"]]
    post_conv = causal_conv1d_trace(history, projected, kernel, None)
    if block_boundary:
        blocks_after = [list(residual_stream)]
        output = post_conv["output"]
    else:
        blocks_after = []
        output = [residual + value for residual, value in zip(residual_stream, post_conv["output"])]
    return {
        "sigmoid_gate": gated["sigmoid_gate"],
        "gated_attention": gated["output"],
        "projected_attention": projected,
        "post_convolution": post_conv,
        "block_boundary": block_boundary,
        "blocks_after": blocks_after,
        "output": output,
    }
