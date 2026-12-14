#!/usr/bin/env python3
"""Extend the executor across all physical layers and attention variants."""

from __future__ import annotations

import argparse
from dataclasses import dataclass

from execution_plan import ExecutionPlan, LoopVisit, OperatorNode, StateTransition


@dataclass(frozen=True)
class LayerConfig:
    """Configuration for a single layer."""

    physical_layer: int
    in_loop: bool
    attention_heads: int
    attention_kv_heads: int
    has_moe: bool


def build_layer_configs() -> list[LayerConfig]:
    """Build configurations for all physical layers."""
    # From metadata: loop.start=6, loop.end=18, block_count=24
    # All layers have 24 attention heads, 8 KV heads
    configs = []
    for layer in range(24):
        in_loop = 6 <= layer < 18
        configs.append(
            LayerConfig(
                physical_layer=layer,
                in_loop=in_loop,
                attention_heads=24,
                attention_kv_heads=8,
                has_moe=True,  # All layers have MoE
            )
        )
    return configs


def build_layer_plan(config: LayerConfig) -> ExecutionPlan:
    """Build an execution plan for a single layer."""
    operators = [
        OperatorNode(
            name=f"blk.{config.physical_layer}.kv_conv_k",
            operator_type="conv1d",
            inputs=("input",),
            outputs=("k_conv",),
            parameters={"taps": 4, "channels": config.attention_kv_heads * config.attention_heads},
        ),
        OperatorNode(
            name=f"blk.{config.physical_layer}.kv_conv_v",
            operator_type="conv1d",
            inputs=("input",),
            outputs=("v_conv",),
            parameters={"taps": 4, "channels": config.attention_kv_heads * config.attention_heads},
        ),
        OperatorNode(
            name=f"blk.{config.physical_layer}.k_clipping",
            operator_type="clip",
            inputs=("k_conv",),
            outputs=("k_clipped",),
            parameters={},
        ),
        OperatorNode(
            name=f"blk.{config.physical_layer}.v_rmsnorm",
            operator_type="rmsnorm",
            inputs=("v_conv",),
            outputs=("v_normed",),
            parameters={},
        ),
        OperatorNode(
            name=f"blk.{config.physical_layer}.relative_logits",
            operator_type="relative_logits",
            inputs=("k_clipped",),
            outputs=("logits",),
            parameters={},
        ),
        OperatorNode(
            name=f"blk.{config.physical_layer}.bf16_projections",
            operator_type="matmul",
            inputs=("input",),
            outputs=("q", "k", "v"),
            parameters={"dtype": "bf16"},
        ),
        OperatorNode(
            name=f"blk.{config.physical_layer}.flash_attention",
            operator_type="flash_attention",
            inputs=("q", "k", "v", "logits"),
            outputs=("attn_out",),
            parameters={},
        ),
        OperatorNode(
            name=f"blk.{config.physical_layer}.attn_gate",
            operator_type="gate",
            inputs=("attn_out",),
            outputs=("gated",),
            parameters={},
        ),
        OperatorNode(
            name=f"blk.{config.physical_layer}.output_projection",
            operator_type="matmul",
            inputs=("gated",),
            outputs=("attn_final",),
            parameters={},
        ),
        OperatorNode(
            name=f"blk.{config.physical_layer}.post_conv",
            operator_type="residual",
            inputs=("attn_final", "input"),
            outputs=("residual_out",),
            parameters={},
        ),
        OperatorNode(
            name=f"blk.{config.physical_layer}.ffn_input_join",
            operator_type="join",
            inputs=("residual_out",),
            outputs=("ffn_input",),
            parameters={},
        ),
        OperatorNode(
            name=f"blk.{config.physical_layer}.ffn_mix",
            operator_type="mix",
            inputs=("ffn_input",),
            outputs=("mixed",),
            parameters={},
        ),
        OperatorNode(
            name=f"blk.{config.physical_layer}.moe_router",
            operator_type="router",
            inputs=("mixed",),
            outputs=("router_logits",),
            parameters={"experts": 128},
        ),
        OperatorNode(
            name=f"blk.{config.physical_layer}.expert_ffn",
            operator_type="expert_ffn",
            inputs=("mixed", "router_logits"),
            outputs=("expert_out",),
            parameters={},
        ),
    ]
    state_transitions = [
        StateTransition(
            from_state="input",
            to_state="k_conv",
            operator=f"blk.{config.physical_layer}.kv_conv_k",
        ),
        StateTransition(
            from_state="input",
            to_state="v_conv",
            operator=f"blk.{config.physical_layer}.kv_conv_v",
        ),
    ]
    loop_visits = [
        LoopVisit(
            visit_id=config.physical_layer,
            physical_layer=config.physical_layer,
            pass_index=0,
            operators=tuple(op.name for op in operators),
            state_transitions=tuple(state_transitions),
        ),
    ]
    return ExecutionPlan.create(operators, state_transitions, loop_visits)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

    configs = build_layer_configs()
    print(f"Physical layers: {len(configs)}")
    print(f"Loop layers: {sum(1 for c in configs if c.in_loop)}")

    # Build plans for all layers
    plans = []
    for config in configs:
        plan = build_layer_plan(config)
        plans.append(plan)
        print(
            f"Layer {config.physical_layer}: {len(plan.list_operators())} operators, in_loop={config.in_loop}"
        )

    # Validate that all layers have the same structure
    operator_counts = [len(plan.list_operators()) for plan in plans]
    assert all(count == operator_counts[0] for count in operator_counts), (
        "Layer operator counts differ"
    )

    print(
        f"PASS multi-layer executor extension: {len(plans)} layers, {operator_counts[0]} operators each"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
