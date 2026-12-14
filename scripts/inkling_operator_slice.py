"""Compose validated scalar primitives in a source-ordered synthetic operator slice."""

from __future__ import annotations

from collections.abc import Sequence

from inkling_attention_reference import one_head_attention_trace
from inkling_control_reference import controller_trace, depth_message_trace
from inkling_conv_reference import causal_conv1d_trace
from inkling_moe_reference import aggregate_expert_outputs, sigmoid_route_trace
from inkling_situ_reference import situ_trace

STAGE_ORDER = [
    "residual_mix",
    "controller",
    "convolution_state",
    "attention",
    "router",
    "selected_situ",
    "aggregate",
]


def _matvec(matrix: Sequence[Sequence[float]], vector: Sequence[float]) -> list[float]:
    if not matrix or any(len(row) != len(vector) for row in matrix):
        raise ValueError("projection dimensions do not match")
    return [
        sum(weight * value for weight, value in zip(row, vector, strict=False)) for row in matrix
    ]


def run_synthetic_operator_slice(inputs: dict) -> dict:
    """Run a scalar composition with all omitted matrix projections supplied as fixture inputs."""
    mixed = depth_message_trace(inputs["mix_states"], inputs["mix_query"])
    controlled = controller_trace(
        mixed["output"],
        inputs["message"],
        inputs["controller_down"],
        inputs["controller_gain"],
        inputs["controller_forget"],
        inputs["controller_epsilon"],
    )
    convolution = causal_conv1d_trace(
        inputs["conv_history"],
        controlled["output"],
        inputs["conv_kernel"],
        inputs["conv_dynamic_taps"],
    )
    attention = one_head_attention_trace(
        convolution["output"],
        inputs["keys"],
        inputs["values"],
        mixed["output"],
        inputs["relative_bias_by_key"],
        inputs["sink_logit"],
    )
    router_logits = _matvec(inputs["router_projection"], attention["output"])
    route = sigmoid_route_trace(
        router_logits,
        inputs["top_k"],
        inputs["weight_scale"],
        inputs["selection_bias"],
        inputs["weight_epsilon"],
    )
    route["router_logits"] = router_logits
    situ_outputs = [[0.0] * len(inputs["situ_gate"][0]) for _ in inputs["situ_gate"]]
    selected_situ = {}
    for expert in route["selected_experts"]:
        activation = situ_trace(
            inputs["situ_gate"][expert],
            inputs["situ_up"][expert],
            inputs["situ_beta"],
            inputs["situ_linear_beta"],
        )
        situ_outputs[expert] = activation["output"]
        selected_situ[str(expert)] = activation
    aggregate = aggregate_expert_outputs(
        situ_outputs, route["selected_experts"], route["scaled_weights"]
    )
    return {
        "stage_order": list(STAGE_ORDER),
        "residual_mix": mixed,
        "controller": controlled,
        "convolution_state": convolution,
        "attention": attention,
        "router_logits": router_logits,
        "router": route,
        "selected_situ": selected_situ,
        "aggregate": aggregate,
    }
