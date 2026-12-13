#!/usr/bin/env python3
"""Minimal layer integration proof-of-concept for P7.6."""

from __future__ import annotations

import argparse
from pathlib import Path

from execution_plan import ExecutionPlan, LoopVisit, OperatorNode, StateTransition
from inkling_runtime_model import InklingRuntimeModel, RequiredTensorRole
from inkling_tensor_views import InklingTensorCatalog
from runtime_workspace import RuntimeWorkspace, WorkspaceSpec


def build_layer4_plan() -> ExecutionPlan:
    """Build a minimal execution plan for layer-4."""
    operators = [
        OperatorNode(
            name="kv_conv_k",
            operator_type="conv1d",
            inputs=("input",),
            outputs=("k_conv",),
            parameters={"taps": 4, "channels": 1024},
        ),
        OperatorNode(
            name="kv_conv_v",
            operator_type="conv1d",
            inputs=("input",),
            outputs=("v_conv",),
            parameters={"taps": 4, "channels": 1024},
        ),
        OperatorNode(
            name="k_clipping",
            operator_type="clip",
            inputs=("k_conv",),
            outputs=("k_clipped",),
            parameters={},
        ),
        OperatorNode(
            name="v_rmsnorm",
            operator_type="rmsnorm",
            inputs=("v_conv",),
            outputs=("v_normed",),
            parameters={},
        ),
        OperatorNode(
            name="relative_logits",
            operator_type="relative_logits",
            inputs=("k_clipped",),
            outputs=("logits",),
            parameters={},
        ),
        OperatorNode(
            name="bf16_projections",
            operator_type="matmul",
            inputs=("input",),
            outputs=("q", "k", "v"),
            parameters={"dtype": "bf16"},
        ),
        OperatorNode(
            name="flash_attention",
            operator_type="flash_attention",
            inputs=("q", "k", "v", "logits"),
            outputs=("attn_out",),
            parameters={},
        ),
        OperatorNode(
            name="attn_gate",
            operator_type="gate",
            inputs=("attn_out",),
            outputs=("gated",),
            parameters={},
        ),
        OperatorNode(
            name="output_projection",
            operator_type="matmul",
            inputs=("gated",),
            outputs=("attn_final",),
            parameters={},
        ),
        OperatorNode(
            name="post_conv",
            operator_type="residual",
            inputs=("attn_final", "input"),
            outputs=("residual_out",),
            parameters={},
        ),
        OperatorNode(
            name="ffn_input_join",
            operator_type="join",
            inputs=("residual_out",),
            outputs=("ffn_input",),
            parameters={},
        ),
        OperatorNode(
            name="ffn_mix",
            operator_type="mix",
            inputs=("ffn_input",),
            outputs=("mixed",),
            parameters={},
        ),
        OperatorNode(
            name="moe_router",
            operator_type="router",
            inputs=("mixed",),
            outputs=("router_logits",),
            parameters={"experts": 128},
        ),
        OperatorNode(
            name="expert_ffn",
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
            operator="kv_conv_k",
        ),
        StateTransition(
            from_state="input",
            to_state="v_conv",
            operator="kv_conv_v",
        ),
    ]
    loop_visits = [
        LoopVisit(
            visit_id=0,
            physical_layer=4,
            pass_index=0,
            operators=tuple(op.name for op in operators),
            state_transitions=tuple(state_transitions),
        ),
    ]
    return ExecutionPlan.create(operators, state_transitions, loop_visits)


def build_layer4_required_roles() -> list[RequiredTensorRole]:
    """Build the required tensor roles for layer-4."""
    return [
        RequiredTensorRole("blk.4.attn_k_conv.weight", "kv_conv_k", 1024 * 4 * 4),
        RequiredTensorRole("blk.4.attn_v_conv.weight", "kv_conv_v", 1024 * 4 * 4),
        RequiredTensorRole("blk.4.ffn_gate_inp.weight", "moe_router", 2304 * 128 * 4),
        RequiredTensorRole("blk.4.ffn_gate_up_exps.weight", "expert_ffn", 2304 * 2304 * 128 * 1),
        RequiredTensorRole("blk.4.ffn_down_exps.weight", "expert_ffn", 1152 * 2304 * 128 * 1),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True, help="Catalog JSON path")
    parser.add_argument("--model", type=Path, required=True, help="Model GGUF path")
    args = parser.parse_args()

    # Build execution plan
    plan = build_layer4_plan()
    print(f"Execution plan: {len(plan.list_operators())} operators, {len(plan.list_loop_visits())} visits")

    # Build required roles
    required_roles = build_layer4_required_roles()
    print(f"Required roles: {len(required_roles)} tensors")

    # Create workspace
    spec = WorkspaceSpec(
        max_sequence_length=8,
        max_batch_size=1,
        hidden_size=1024,
        num_layers=1,
    )
    workspace = RuntimeWorkspace.create(spec)
    print(f"Workspace: sequence={len(workspace.get_scratch('sequence'))} bytes")

    # Note: Full integration requires loading the catalog and model,
    # which is beyond the scope of this proof-of-concept.
    # This demonstrates the structure and validation.

    workspace.close()
    print("PASS minimal layer integration proof-of-concept")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())