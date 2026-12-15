"""Pure CPU reference for Inkling cross-pass message mixing and controllers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import cast

Vector = Sequence[float]
Matrix = Sequence[Sequence[float]]


def pass_seed(prelude_output: Vector, pass_index: int, pass_count: int) -> list[float]:
    """Every core pass restarts from the saved prelude output."""
    if not prelude_output:
        raise ValueError("prelude output must not be empty")
    if pass_count <= 0 or not 0 <= pass_index < pass_count:
        raise ValueError("pass index out of range")
    return list(prelude_output)


def rms_normalize(vector: Vector, epsilon: float = 1e-6) -> list[float]:
    if not vector:
        raise ValueError("vector must not be empty")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    scale = math.sqrt(sum(value * value for value in vector) / len(vector) + epsilon)
    return [value / scale for value in vector]


def _matvec(matrix: Matrix, vector: Vector, output_size: int, input_size: int) -> list[float]:
    if len(matrix) != output_size or any(len(row) != input_size for row in matrix):
        raise ValueError("matrix dimensions do not match input/output sizes")
    return [
        sum(weight * value for weight, value in zip(row, vector, strict=False)) for row in matrix
    ]


def depth_message_trace(states: Sequence[Vector], query: Vector) -> dict[str, list]:
    """Return deterministic one-query residual-mix intermediates."""
    if not states:
        raise ValueError("at least one bank state is required")
    width = len(query)
    if width == 0 or any(len(state) != width for state in states):
        raise ValueError("query and bank states must have the same nonzero width")
    normalized = [rms_normalize(state) for state in states]
    scores = [
        sum(q * x for q, x in zip(query, state, strict=False)) / math.sqrt(width)
        for state in normalized
    ]
    peak = max(scores)
    weights = [math.exp(score - peak) for score in scores]
    total = sum(weights)
    weights = [weight / total for weight in weights]
    output = [
        sum(weight * state[index] for weight, state in zip(weights, normalized, strict=False))
        for index in range(width)
    ]
    return {"normalized_states": normalized, "scores": scores, "weights": weights, "output": output}


def depth_message(states: Sequence[Vector], query: Vector) -> list[float]:
    """Softmax attention over individually RMS-normalized pass states."""
    return depth_message_trace(states, query)["output"]


def previous_pass_bank(
    core_block_outputs: Sequence[Vector], pass_output: Vector
) -> tuple[list[list[float]], list[float]]:
    """Return prior core blocks after the first and the prior pass output separately."""
    if not core_block_outputs:
        raise ValueError("previous pass must contain at least one core block output")
    width = len(pass_output)
    if width == 0 or any(len(state) != width for state in core_block_outputs):
        raise ValueError("pass states must have a matching nonzero width")
    # Upstream graph construction skips the first core block when building bank.
    return [list(state) for state in core_block_outputs[1:]], list(pass_output)


def controller_trace(
    cur: Vector, message: Vector, down: Matrix, gain: Matrix, forget: Matrix, epsilon: float = 1e-6
) -> dict[str, list | float]:
    """Return deterministic controller intermediates for one vector pair."""
    if not cur or len(cur) != len(message):
        raise ValueError("cur and message must have the same nonzero width")
    width = len(cur)
    normalized_cur = rms_normalize(cur, epsilon)
    normalized_message = rms_normalize(message, epsilon)
    gate_input = normalized_cur + normalized_message
    rank = len(down)
    if rank == 0:
        raise ValueError("controller rank must be positive")
    hidden = _matvec(down, gate_input, rank, 2 * width)
    gain_pre = _matvec(gain, hidden, width, rank)
    forget_pre = _matvec(forget, hidden, width, rank)
    gain_values = [math.tanh(value) for value in gain_pre]
    forget_values = [math.tanh(value) for value in forget_pre]
    output = [
        current * (1.0 - forget_value) + incoming * gain_value
        for current, incoming, forget_value, gain_value in zip(
            cur, message, forget_values, gain_values, strict=False
        )
    ]
    return {
        "normalized_cur": normalized_cur,
        "normalized_message": normalized_message,
        "gate_input": gate_input,
        "hidden": hidden,
        "gain_pre_tanh": gain_pre,
        "forget_pre_tanh": forget_pre,
        "gain": gain_values,
        "forget": forget_values,
        "output": output,
    }


def controller(
    cur: Vector, message: Vector, down: Matrix, gain: Matrix, forget: Matrix, epsilon: float = 1e-6
) -> list[float]:
    """Apply RMS-normalized low-rank tanh gain/forget gates to one vector pair."""
    return cast(
        "list[float]", controller_trace(cur, message, down, gain, forget, epsilon)["output"]
    )
