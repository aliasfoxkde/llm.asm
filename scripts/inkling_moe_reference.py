"""Scalar sigmoid top-k router reference for Inkling's SITU MoE path."""

from __future__ import annotations

import math
from collections.abc import Sequence


def sigmoid_route_trace(
    logits: Sequence[float],
    top_k: int,
    weight_scale: float,
    selection_bias: Sequence[float] | None = None,
    weight_epsilon: float = 1e-20,
) -> dict[str, list | float]:
    """Trace sigmoid selection and weights before selected expert computation."""
    if not logits:
        raise ValueError("router logits must be nonempty")
    if selection_bias is None:
        selection_bias = [0.0] * len(logits)
    if len(selection_bias) != len(logits) or any(
        not math.isfinite(value) for value in selection_bias
    ):
        raise ValueError("selection bias must be finite and match the expert count")
    if not 0 < top_k <= len(logits):
        raise ValueError("top_k must be within the expert count")
    if any(not math.isfinite(value) for value in logits) or not math.isfinite(weight_scale):
        raise ValueError("router logits and weight scale must be finite")
    if not math.isfinite(weight_epsilon) or weight_epsilon <= 0:
        raise ValueError("weight epsilon must be finite and positive")
    if len(set(logits)) != len(logits):
        raise ValueError("equal router logits have no pinned upstream tie order")

    probabilities = [1.0 / (1.0 + math.exp(-value)) for value in logits]
    selection_scores = [
        probability + bias for probability, bias in zip(probabilities, selection_bias, strict=False)
    ]
    if len(set(selection_scores)) != len(selection_scores):
        raise ValueError("equal selection scores have no pinned upstream tie order")
    selected = sorted(range(len(logits)), key=lambda index: selection_scores[index], reverse=True)[
        :top_k
    ]
    selected_weights = [probabilities[index] for index in selected]
    denominator = sum(selected_weights) + weight_epsilon
    normalized = [weight / denominator for weight in selected_weights]
    applied_scale = weight_scale if weight_scale not in (0.0, 1.0) else 1.0
    scaled = [weight * applied_scale for weight in normalized]
    return {
        "probabilities": probabilities,
        "selection_scores": selection_scores,
        "selected_experts": selected,
        "selected_weights": selected_weights,
        "denominator": denominator,
        "normalized_weights": normalized,
        "scaled_weights": scaled,
    }


def aggregate_expert_outputs(
    expert_outputs: Sequence[Sequence[float]],
    selected_experts: Sequence[int],
    scaled_weights: Sequence[float],
) -> list[float]:
    """Apply routed weights to already computed expert outputs and sum by channel."""
    if not selected_experts or len(selected_experts) != len(scaled_weights):
        raise ValueError("selected experts and weights must have matching nonzero length")
    if any(index < 0 or index >= len(expert_outputs) for index in selected_experts):
        raise ValueError("selected expert index is out of range")
    width = len(expert_outputs[selected_experts[0]])
    if not width or any(len(expert_outputs[index]) != width for index in selected_experts):
        raise ValueError("selected expert outputs must have a matching nonzero width")
    return [
        sum(
            weight * expert_outputs[expert][channel]
            for expert, weight in zip(selected_experts, scaled_weights, strict=False)
        )
        for channel in range(width)
    ]


def sigmoid_topk_trace(
    logits: Sequence[float],
    expert_outputs: Sequence[Sequence[float]],
    top_k: int,
    weight_scale: float,
    selection_bias: Sequence[float] | None = None,
    weight_epsilon: float = 1e-20,
) -> dict[str, list | float]:
    """Trace selection/weights and aggregate the supplied expert outputs."""
    if not logits or len(logits) != len(expert_outputs):
        raise ValueError("logits and expert outputs must be nonempty and aligned")
    route = sigmoid_route_trace(logits, top_k, weight_scale, selection_bias, weight_epsilon)
    selected = route["selected_experts"]
    weights = route["scaled_weights"]
    assert isinstance(selected, list) and isinstance(weights, list)
    route["output"] = aggregate_expert_outputs(expert_outputs, selected, weights)
    return route
