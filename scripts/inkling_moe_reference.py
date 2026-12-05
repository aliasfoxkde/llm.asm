"""Scalar sigmoid top-k router reference for Inkling's SITU MoE path."""

from __future__ import annotations

import math
from collections.abc import Sequence


def sigmoid_topk_trace(logits: Sequence[float], expert_outputs: Sequence[Sequence[float]],
                       top_k: int, weight_scale: float,
                       selection_bias: Sequence[float] | None = None,
                       weight_epsilon: float = 1e-20) -> dict[str, list | float]:
    """Trace unique-logit sigmoid selection, normalized weights, scaling and output mix."""
    if not logits or len(logits) != len(expert_outputs):
        raise ValueError("logits and expert outputs must be nonempty and aligned")
    if selection_bias is None:
        selection_bias = [0.0] * len(logits)
    if len(selection_bias) != len(logits) or any(not math.isfinite(value) for value in selection_bias):
        raise ValueError("selection bias must be finite and match the expert count")
    if not 0 < top_k <= len(logits):
        raise ValueError("top_k must be within the expert count")
    if any(not math.isfinite(value) for value in logits) or not math.isfinite(weight_scale):
        raise ValueError("router logits and weight scale must be finite")
    if not math.isfinite(weight_epsilon) or weight_epsilon <= 0:
        raise ValueError("weight epsilon must be finite and positive")
    width = len(expert_outputs[0])
    if not width or any(len(output) != width for output in expert_outputs):
        raise ValueError("expert outputs must have a matching nonzero width")
    if len(set(logits)) != len(logits):
        raise ValueError("equal router logits have no pinned upstream tie order")

    probabilities = [1.0 / (1.0 + math.exp(-value)) for value in logits]
    selection_scores = [probability + bias for probability, bias in zip(probabilities, selection_bias)]
    if len(set(selection_scores)) != len(selection_scores):
        raise ValueError("equal selection scores have no pinned upstream tie order")
    selected = sorted(range(len(logits)), key=lambda index: selection_scores[index], reverse=True)[:top_k]
    selected_weights = [probabilities[index] for index in selected]
    denominator = sum(selected_weights) + weight_epsilon
    normalized = [weight / denominator for weight in selected_weights]
    applied_scale = weight_scale if weight_scale not in (0.0, 1.0) else 1.0
    scaled = [weight * applied_scale for weight in normalized]
    output = [
        sum(weight * expert_outputs[expert][channel] for expert, weight in zip(selected, scaled))
        for channel in range(width)
    ]
    return {
        "probabilities": probabilities,
        "selection_scores": selection_scores,
        "selected_experts": selected,
        "selected_weights": selected_weights,
        "denominator": denominator,
        "normalized_weights": normalized,
        "scaled_weights": scaled,
        "output": output,
    }
