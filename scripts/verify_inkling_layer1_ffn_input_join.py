#!/usr/bin/env python3
"""Validate the layer-1 attn_out residual bridge into ffn_inp."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from verify_inkling_flash_attn import MODEL_SHA256, SOURCE_REVISION
from verify_inkling_layer1_output_projection import parse_capture_stages, sha256_file

GRAPH_SOURCE_SHA256 = "bd12e7d43fa1854de1545097524575e100fa5ad9b803c30afe701d7bcb65bce8"
POST_CONV_CAPTURE_SHA256 = (
    "b3c96018a3b3b867acb738354cca93da73f9199f28fe383b0b00ea6d18c891da"
)
STAGE_SHAPES = {
    "flash": ((128, 24, 8, 1), "node_232"),
    "gate_input": ((2304, 8, 1, 1), "node_178"),
    "gate_preact": ((3072, 8, 1, 1), "node_235"),
    "gate_sigmoid": ((3072, 8, 1, 1), "node_236"),
    "gated_attention": ((3072, 8, 1, 1), "node_237"),
    "projection_input": ((3072, 8, 1, 1), "node_237"),
    "projection_output": ((2304, 8, 1, 1), "node_238"),
    "conv_window": ((11, 2304, 1, 1), "node_241"),
    "conv_weights": ((4, 2304, 1, 1), "blk.1.attn_post_conv.weight"),
    "conv_raw": ((2304, 8, 1, 1), "node_245"),
    "conv_reshaped": ((2304, 8, 1, 1), " (reshaped)"),
    "conv_residual": ((2304, 8, 1, 1), "node_247"),
    "attn_out": ((2304, 8, 1, 1), "attn_out-1"),
    "block_input": ((2304, 8, 1, 1), "l_out-0"),
    "ffn_inp": ((2304, 8, 1, 1), "ffn_inp-1"),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--post-conv-capture", type=Path, required=True)
    parser.add_argument("--model-graph-source", type=Path, required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--capture-source-sha256", required=True)
    parser.add_argument("--capture-binary-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.model_sha256 != MODEL_SHA256:
        raise ValueError("model SHA-256 differs from pinned Inkling artifact")
    source_hash = sha256_file(args.model_graph_source)
    if source_hash != GRAPH_SOURCE_SHA256:
        raise ValueError("pinned Inkling2 graph source differs")
    post_conv_hash = sha256_file(args.post_conv_capture)
    if post_conv_hash != POST_CONV_CAPTURE_SHA256:
        raise ValueError("P1.384 post-convolution capture identity differs")
    source = args.model_graph_source.read_text(encoding="utf-8")
    required_source = (
        "if (ip % hparams.attn_res_block_size == 0) {",
        "blocks.push_back(inpSA);",
        "cur = ggml_add(ctx0, inpSA, cur);",
        "ggml_tensor * ffn_inp = cur;",
        'cb(ffn_inp, "ffn_inp", il);',
    )
    if any(fragment not in source for fragment in required_source):
        raise ValueError("pinned source residual branch or callback contract differs")

    metadata, stages = parse_capture_stages(
        args.capture, expected_format="inkling-layer1-ffn-input-join-v1"
    )
    if set(stages) != set(STAGE_SHAPES):
        raise ValueError(f"capture stages differ: {sorted(stages)}")
    expected_metadata = {
        "source_revision": SOURCE_REVISION,
        "prompt_token_count": "8",
        "position_ids": "0,1,2,3,4,5,6,7",
        "visit": "0",
        "slot": "0",
        "flash_callback_requests": "48",
        "flash_callback_observations": "48",
        "attn_out_node": "attn_out-1",
        "residual_add_node": "ffn_inp-1",
        "block_input_node": "l_out-0",
        "ffn_inp_node": "ffn_inp-1",
        "attn_out_callback_requests": "1",
        "attn_out_callback_observations": "1",
        "ffn_inp_callback_requests": "1",
        "ffn_inp_callback_observations": "1",
    }
    if any(metadata.get(key) != value for key, value in expected_metadata.items()):
        raise ValueError(
            "source, callback count, layer/slot or residual graph identity differs"
        )

    attention_output = stages["attn_out"]["values"].reshape(8, 2304)
    block_input = stages["block_input"]["values"].reshape(8, 2304)
    ffn_input = stages["ffn_inp"]["values"].reshape(8, 2304)
    for name, (expected_shape, expected_node) in STAGE_SHAPES.items():
        stage = stages[name]
        if (
            stage["shape"] != expected_shape
            or stage["node"] != expected_node
            or stage["type"] != "f32"
        ):
            raise ValueError(f"{name} F32 shape differs")
        if not np.isfinite(stage["values"]).all():
            raise ValueError(f"{name} contains non-finite values")

    post_metadata, post_stages = parse_capture_stages(
        args.post_conv_capture, expected_format="inkling-layer1-post-conv-v1"
    )
    if post_metadata.get("attn_out_node") != "attn_out-1":
        raise ValueError("P1.384 layer-1 attn_out identity differs")
    prior_output = post_stages["attn_out"]["values"].reshape(8, 2304)
    if not np.array_equal(attention_output, prior_output):
        raise ValueError("layer-1 attn_out differs from P1.384 post-convolution output")

    expected_ffn_input = np.add(block_input, attention_output, dtype=np.float32)
    errors = np.abs(ffn_input - expected_ffn_input)
    max_error = float(np.max(errors))
    if max_error != 0.0:
        raise AssertionError(
            f"ffn_inp differs from source-ordered F32 residual add: {max_error}"
        )

    result = {
        "task": "P1.385",
        "result": "PASS layer-1 attention residual bridge into ffn_inp",
        "model_sha256": args.model_sha256,
        "source_revision": SOURCE_REVISION,
        "model_graph_source_sha256": source_hash,
        "capture_sha256": sha256_file(args.capture),
        "capture_source_sha256": args.capture_source_sha256,
        "capture_binary_sha256": args.capture_binary_sha256,
        "post_conv_capture_sha256": post_conv_hash,
        "position_ids": list(range(8)),
        "visit": 0,
        "state_slot": 0,
        "block_input_node": "l_out-0",
        "attn_out_node": "attn_out-1",
        "residual_add_node": "ffn_inp-1",
        "ffn_inp_node": "ffn_inp-1",
        "flash_callback_requests": 48,
        "flash_callback_observations": 48,
        "attn_out_callback_requests": 1,
        "attn_out_callback_observations": 1,
        "ffn_inp_callback_requests": 1,
        "ffn_inp_callback_observations": 1,
        "attn_out_matches_p1_384_bitwise": True,
        "ffn_inp_max_absolute_error": max_error,
        "ffn_inp_bitwise_exact": True,
        "elements": int(ffn_input.size),
        "full_runtime_claim": False,
        "performance_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("PASS P1.385; layer-1 ffn_inp residual addition is bitwise exact")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
