"""Scalar reference for Inkling's SITU gated expert activation."""

from __future__ import annotations

import math
from collections.abc import Sequence


def situ_trace(
    gate: Sequence[float], up: Sequence[float], beta: float, linear_beta: float
) -> dict[str, list[float]]:
    """Trace beta*tanh(gate/beta)*sigmoid(gate) times bounded or linear up."""
    if not gate or len(gate) != len(up):
        raise ValueError("gate and up vectors must have matching nonzero width")
    if not math.isfinite(beta) or beta <= 0 or not math.isfinite(linear_beta) or linear_beta < 0:
        raise ValueError("beta must be positive and linear_beta must be nonnegative")
    if any(not math.isfinite(value) for value in (*gate, *up)):
        raise ValueError("gate and up values must be finite")
    bounded_gate = [beta * math.tanh(value / beta) for value in gate]
    sigmoid_gate = [1.0 / (1.0 + math.exp(-value)) for value in gate]
    gate_activation = [a * b for a, b in zip(bounded_gate, sigmoid_gate, strict=False)]
    bounded_up = (
        [linear_beta * math.tanh(value / linear_beta) for value in up]
        if linear_beta > 0
        else list(up)
    )
    output = [a * b for a, b in zip(gate_activation, bounded_up, strict=False)]
    return {
        "bounded_gate": bounded_gate,
        "sigmoid_gate": sigmoid_gate,
        "gate_activation": gate_activation,
        "bounded_up": bounded_up,
        "output": output,
    }
