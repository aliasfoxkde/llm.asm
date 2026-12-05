"""Scalar one-head Inkling relative-bias attention reference."""

from __future__ import annotations

import math
from collections.abc import Sequence


def one_head_attention_trace(query: Sequence[float], keys: Sequence[Sequence[float]],
                             values: Sequence[Sequence[float]],
                             relative_query: Sequence[float],
                             relative_bias_by_key: Sequence[Sequence[float]],
                             sink_logit: float) -> dict[str, list[float] | list[list[float]] | float]:
    """Trace one head; relative bias is added after scaled QK and sink is a zero logit."""
    if not query or not keys or len(keys) != len(values) or len(keys) != len(relative_bias_by_key):
        raise ValueError("query, keys, values and per-key relative bias must be nonempty and aligned")
    dim = len(query)
    rel_dim = len(relative_query)
    if not rel_dim or any(len(row) != dim for row in (*keys, *values)):
        raise ValueError("query, key and value dimensions must match and be nonzero")
    if any(len(row) != rel_dim for row in relative_bias_by_key):
        raise ValueError("relative-bias dimensions do not match the relative query")

    raw_qk = [sum(q * k for q, k in zip(query, key)) for key in keys]
    scaled_qk = [score / math.sqrt(dim) for score in raw_qk]
    relative_scores = [
        sum(q * b for q, b in zip(relative_query, bias)) for bias in relative_bias_by_key
    ]
    relative_with_sink = [score - sink_logit for score in relative_scores]
    logits = [score + bias for score, bias in zip(scaled_qk, relative_with_sink)]
    # Inkling subtracts the learned sink projection from each key bias, then
    # adds one zero-valued sink to the softmax denominator.
    peak = max([0.0, *logits])
    key_exp = [math.exp(logit - peak) for logit in logits]
    sink_exp = math.exp(-peak)
    denominator = sum(key_exp) + sink_exp
    key_weights = [weight / denominator for weight in key_exp]
    sink_weight = sink_exp / denominator
    output = [
        sum(weight * value[index] for weight, value in zip(key_weights, values))
        for index in range(dim)
    ]
    return {
        "raw_qk": raw_qk,
        "scaled_qk": scaled_qk,
        "relative_scores": relative_scores,
        "relative_scores_after_sink": relative_with_sink,
        "logits": logits,
        "key_weights": key_weights,
        "sink_weight": sink_weight,
        "output": output,
    }
