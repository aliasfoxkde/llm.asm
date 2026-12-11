"""Scalar causal short-convolution and recurrent-history reference."""

from __future__ import annotations

import math
from collections.abc import Sequence


def causal_conv1d_trace(history: Sequence[float], current: Sequence[float],
                        static_kernel: Sequence[float],
                        dynamic_taps: Sequence[float] | None = None) -> dict[str, list[float]]:
    """Trace one channel using pinned GGML window order and Inkling residual scaling."""
    n_conv = len(static_kernel)
    if n_conv < 2 or len(history) != n_conv - 1:
        raise ValueError("history must contain exactly kernel_width - 1 values")
    if not current:
        raise ValueError("current sequence must not be empty")
    if dynamic_taps is not None and len(dynamic_taps) != n_conv:
        raise ValueError("dynamic tap count must match kernel width")

    x = list(history) + list(current)
    static = [
        sum(x[token + lag] * static_kernel[lag] for lag in range(n_conv))
        for token in range(len(current))
    ]
    dynamic = [0.0] * len(current)
    if dynamic_taps is not None:
        dynamic = [
            sum(x[token + n_conv - 1 - lag] * dynamic_taps[lag] for lag in range(n_conv))
            for token in range(len(current))
        ]
    divisor = math.sqrt((2 if dynamic_taps is not None else 1) * n_conv + 1)
    output = [
        (current[token] + static[token] + dynamic[token]) / divisor
        for token in range(len(current))
    ]
    # Upstream stores the final n_conv-1 entries of [history, current].
    next_history = x[-(n_conv - 1):]
    return {
        "joined_history_and_current": x,
        "static_convolution": static,
        "dynamic_convolution": dynamic,
        "output": output,
        "next_history": next_history,
    }
