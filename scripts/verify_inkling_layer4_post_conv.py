#!/usr/bin/env python3
"""Validate layer-4 attention post-projection convolution and attn_out."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from verify_inkling_flash_attn import MODEL_SHA256, SOURCE_REVISION
from verify_inkling_layer4_attn_gate import capture_content_sha256, parse_gate_capture
from verify_inkling_layer4_output_projection import file_sha256

GRAPH_SOURCE_SHA256 = "bd12e7d43fa1854de1545097524575e100fa5ad9b803c30afe701d7bcb65bce8"
CPU_OPS_SOURCE_SHA256 = (
    "15e3bf98d71c38a6485eea4531544b20820961c509525452baa4ac31d05a8ec9"
)
STAGES = {
    "flash": ((128, 24, 8, 1), None),
    "gate_input": ((2304, 8, 1, 1), None),
    "gate_preact": ((3072, 8, 1, 1), None),
    "gate_sigmoid": ((3072, 8, 1, 1), None),
    "gated_attention": ((3072, 8, 1, 1), None),
    "projection_input": ((3072, 8, 1, 1), None),
    "projection_output": ((2304, 8, 1, 1), None),
    "conv_window": ((11, 2304, 1, 1), None),
    "conv_weights": ((4, 2304, 1, 1), "blk.4.attn_post_conv.weight"),
    "conv_raw": ((2304, 8, 1, 1), None),
    "conv_reshaped": ((2304, 8, 1, 1), None),
    "conv_residual": ((2304, 8, 1, 1), None),
    "attn_out": ((2304, 8, 1, 1), None),
}


def tensor(stages: dict[str, dict[str, object]], name: str) -> np.ndarray:
    shape, node = STAGES[name]
    record = stages[name]
    if record["shape"] != shape or (node and record["node"] != node) or record["type"] != "f32":
        raise ValueError(f"captured graph tensor contract differs for {name}")
    values = record["values"]
    if not np.isfinite(values).all():
        raise ValueError(f"non-finite data in {name}")
    return values.reshape(tuple(reversed(shape)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--projection-capture", type=Path, required=True)
    parser.add_argument("--projection-validation", type=Path, required=True)
    parser.add_argument("--model-graph-source", type=Path, required=True)
    parser.add_argument("--cpu-ops-source-sha256", required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--capture-source-sha256", required=True)
    parser.add_argument("--capture-binary-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--atol", type=float, default=2e-6)
    args = parser.parse_args()

    if args.model_sha256 != MODEL_SHA256:
        raise ValueError("model SHA-256 differs from pinned Inkling model")
    graph_source_hash = file_sha256(args.model_graph_source)
    cpu_ops_source_hash = args.cpu_ops_source_sha256
    if (
        graph_source_hash != GRAPH_SOURCE_SHA256
        or cpu_ops_source_hash != CPU_OPS_SOURCE_SHA256
    ):
        raise ValueError("pinned model graph or GGML CPU operator source differs")

    metadata, stages = parse_gate_capture(args.capture, "inkling-layer4-post-conv-v1")
    if set(stages) != set(STAGES):
        raise ValueError(f"capture stages differ: {sorted(stages)}")
    expected_metadata = {
        "source_revision": SOURCE_REVISION,
        "prompt_token_count": "8",
        "position_ids": "0,1,2,3,4,5,6,7",
        "visit": "0",
        "slot": "0",
        "flash_callback_requests": "48",
        "flash_callback_observations": "48",
        "gate_weight_name": "blk.4.attn_gate.weight",
        "output_weight_name": "blk.4.attn_output.weight",
        "output_weight_shape": "3072,2304,1,1",
        "convolution_weight_name": "blk.4.attn_post_conv.weight",
        "convolution_weight_shape": "4,2304,1,1",
        "convolution_window_shape": "11,2304,1,1",
        "convolution_raw_shape": "2304,8,1,1",
    }
    if any(metadata.get(key) != value for key, value in expected_metadata.items()):
        raise ValueError("source, prompt, layer/slot or graph binding differs")
    stage_metadata = {
        "flash": "flash_node",
        "gate_input": "gate_input_node",
        "gate_preact": "gate_projection_node",
        "gate_sigmoid": "sigmoid_node",
        "gated_attention": "gated_node",
        "projection_output": "output_projection_node",
        "conv_raw": "convolution_node",
        "conv_residual": "residual_node",
        "attn_out": "attn_out_node",
    }
    if any(stages[name]["node"] != metadata.get(key) for name, key in stage_metadata.items()):
        raise ValueError("captured tensor graph nodes differ from ancestry metadata")

    prior = json.loads(args.projection_validation.read_text(encoding="utf-8"))
    if prior.get("task") != "P1.428" or prior.get("capture_sha256") != capture_content_sha256(args.projection_capture):
        raise ValueError("P1.428 projection capture identity differs")
    if metadata.get("output_weight_type") != prior.get("weight_type"):
        raise ValueError("output projection active weight type changed between captures")
    _, prior_stages = parse_gate_capture(
        args.projection_capture, "inkling-layer4-output-projection-v1")
    if not np.array_equal(
        stages["projection_output"]["values"],
        prior_stages["projection_output"]["values"],
    ):
        raise ValueError("post-convolution projection differs from P1.428")

    projection = tensor(stages, "projection_output").reshape(8, 2304)
    window = tensor(stages, "conv_window").reshape(2304, 11)
    weights = tensor(stages, "conv_weights").reshape(2304, 4)
    conv_actual = tensor(stages, "conv_raw").reshape(8, 2304)
    conv_reshaped = tensor(stages, "conv_reshaped").reshape(8, 2304)
    residual_actual = tensor(stages, "conv_residual").reshape(8, 2304)
    attn_out = tensor(stages, "attn_out").reshape(8, 2304)

    if not np.array_equal(window[:, 3:], projection.T):
        raise AssertionError("causal window suffix differs from projection output")
    if np.count_nonzero(window[:, :3]) != 0:
        raise AssertionError("initial recurrent history is not all zero")

    # Match the pinned source's four-tap, left-to-right F32 accumulation.
    convolution_reference = np.zeros((8, 2304), dtype=np.float32)
    for token in range(8):
        for channel in range(2304):
            total = np.float32(0.0)
            for tap in range(4):
                product = np.float32(
                    window[channel, token + tap] * weights[channel, tap]
                )
                total = np.float32(total + product)
            convolution_reference[token, channel] = total
    convolution_error = float(np.max(np.abs(conv_actual - convolution_reference)))
    reshape_error = float(np.max(np.abs(conv_reshaped - conv_actual)))
    residual_reference = np.add(projection, conv_reshaped, dtype=np.float32)
    residual_error = float(np.max(np.abs(residual_actual - residual_reference)))
    scale = float.fromhex(metadata["attn_out_scale_hex"])
    expected_scale = float(np.float32(1.0 / math.sqrt(5.0)))
    if scale != expected_scale:
        raise ValueError(f"attention output scale differs from 1/sqrt(5): {scale}")
    scaled_reference = np.multiply(
        residual_reference, np.float32(scale), dtype=np.float32
    )
    scale_error = float(np.max(np.abs(attn_out - scaled_reference)))
    errors = [convolution_error, reshape_error, residual_error, scale_error]
    if max(errors) > args.atol:
        raise AssertionError(
            f"post-convolution chain max error {max(errors)} exceeds {args.atol}"
        )

    result = {
        "task": "P1.429",
        "result": "PASS layer-4 causal post-projection convolution and attn_out",
        "model_sha256": args.model_sha256,
        "source_revision": SOURCE_REVISION,
        "model_graph_source_sha256": graph_source_hash,
        "ggml_cpu_ops_source_sha256": cpu_ops_source_hash,
        "capture_sha256": capture_content_sha256(args.capture),
        "capture_source_sha256": args.capture_source_sha256,
        "capture_binary_sha256": args.capture_binary_sha256,
        "position_ids": list(range(8)),
        "visit": 0,
        "state_slot": 0,
        "graph_nodes": {key: metadata[key] for key in stage_metadata.values()},
        "convolution_kernel": "GGML SSM_CONV F32 scalar, 4 taps, 2304 channels, 8 tokens",
        "initial_history_zero": True,
        "window_suffix_equals_projection_bitwise": True,
        "convolution_max_absolute_error": convolution_error,
        "reshape_max_absolute_error": reshape_error,
        "residual_max_absolute_error": residual_error,
        "attn_out_scale_hex": metadata["attn_out_scale_hex"],
        "attn_out_scale_expected": "1/sqrt(5)",
        "attn_out_max_absolute_error": scale_error,
        "absolute_tolerance": args.atol,
        "elements": 18432,
        "cpu_only": True,
        "full_runtime_claim": False,
        "performance_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"PASS P1.429; post-convolution chain max error {max(errors):.7g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
