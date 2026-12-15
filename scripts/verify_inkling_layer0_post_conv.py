#!/usr/bin/env python3
"""Verify the layer-0 causal convolution, residual and attn_out bridge."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import cast

import numpy as np

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
STAGES = {
    "flash": ((128, 24, 8, 1), "node_69"),
    "gate_input": ((2304, 8, 1, 1), "node_14"),
    "gate_preact": ((3072, 8, 1, 1), "node_72"),
    "gate_sigmoid": ((3072, 8, 1, 1), "node_73"),
    "gated_attention": ((3072, 8, 1, 1), "node_74"),
    "projection_input": ((3072, 8, 1, 1), "node_74"),
    "projection_output": ((2304, 8, 1, 1), "node_75"),
    "conv_window": ((11, 2304, 1, 1), "node_78"),
    "conv_weights": ((4, 2304, 1, 1), "blk.0.attn_post_conv.weight"),
    "conv_raw": ((2304, 8, 1, 1), "node_84"),
    "conv_reshaped": ((2304, 8, 1, 1), " (reshaped)"),
    "conv_residual": ((2304, 8, 1, 1), "node_86"),
    "attn_out": ((2304, 8, 1, 1), "ffn_inp-0"),
}
METADATA_KEYS = {
    "flash_callback_requests",
    "flash_callback_observations",
    "gate_weight_name",
    "flash_node",
    "flash_bias_source",
    "gate_projection_node",
    "sigmoid_node",
    "gated_node",
    "output_weight_name",
    "output_weight_type",
    "output_weight_shape",
    "output_projection_node",
    "convolution_node",
    "convolution_weight_name",
    "convolution_weight_shape",
    "convolution_window_shape",
    "convolution_raw_shape",
    "residual_node",
    "attn_out_node",
    "attn_out_scale_hex",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_capture(path: Path) -> tuple[dict[str, str], dict[str, dict[str, object]]]:
    opener = gzip.open if path.suffix == ".gz" else open
    metadata: dict[str, str] = {}
    stages: dict[str, dict[str, object]] = {}
    current: dict[str, str] | None = None
    with opener(path, "rt") as stream:
        if next(stream, "").rstrip("\n") != "format\tinkling-layer0-post-conv-v1":
            raise ValueError("unsupported layer-0 post-convolution capture")
        for line_number, line in enumerate(stream, 2):
            key, sep, value = line.rstrip("\n").partition("\t")
            if not sep:
                raise ValueError(f"malformed capture line {line_number}")
            if key == "stage":
                if current is not None:
                    stages[current["stage"]] = current  # type: ignore[assignment]
                current = {"stage": value}
            elif key in METADATA_KEYS or current is None:
                if key in metadata:
                    raise ValueError(f"duplicate metadata field {key}")
                metadata[key] = value
            else:
                if key in current:
                    raise ValueError(f"duplicate stage field {key}")
                current[key] = value
                if key == "values_hex":
                    shape = tuple(int(x) for x in current["shape"].split(","))
                    values = np.fromiter(
                        (float.fromhex(x) for x in value.split(",")), dtype=np.float32
                    )
                    if math.prod(shape) != values.size:
                        raise ValueError(f"element count differs for {current['stage']}")
                    current["shape"] = shape  # type: ignore[assignment]
                    current["values"] = values
    if current is not None:
        stages[current["stage"]] = current  # type: ignore[assignment]
    return metadata, stages


def tensor(stages: dict[str, dict[str, object]], name: str, shape: tuple[int, ...]) -> np.ndarray:
    record = stages[name]
    if record["shape"] != shape or record["type"] != "f32" or record["node"] != STAGES[name][1]:
        raise ValueError(f"captured tensor contract differs for {name}")
    values = cast("np.ndarray", record["values"])
    if not np.isfinite(values).all():
        raise ValueError(f"non-finite data in {name}")
    return values.reshape(shape[::-1]).squeeze()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--capture-source-sha256", required=True)
    parser.add_argument("--capture-binary-sha256", required=True)
    parser.add_argument("--upstream-source-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--atol", type=float, default=2e-6)
    args = parser.parse_args()
    if args.model_sha256 != MODEL_SHA256:
        raise ValueError("model SHA-256 differs from pinned model")
    metadata, stages = parse_capture(args.capture)
    if set(stages) != set(STAGES):
        raise ValueError(f"stage set differs: {sorted(stages)}")
    for name, (shape, _) in STAGES.items():
        tensor(stages, name, shape)
    required_metadata = {
        "source_revision": SOURCE_REVISION,
        "prompt_token_count": "8",
        "position_ids": "0,1,2,3,4,5,6,7",
        "visit": "0",
        "slot": "0",
        "flash_callback_requests": "48",
        "flash_callback_observations": "48",
        "gate_weight_name": "blk.0.attn_gate.weight",
        "flash_node": "node_69",
        "flash_bias_source": "node_68",
        "gate_projection_node": "node_72",
        "sigmoid_node": "node_73",
        "gated_node": "node_74",
        "output_weight_name": "blk.0.attn_output.weight",
        "output_weight_type": "q6_K",
        "output_weight_shape": "3072,2304,1,1",
        "output_projection_node": "node_75",
        "convolution_node": "node_84",
        "convolution_weight_name": "blk.0.attn_post_conv.weight",
        "convolution_weight_shape": "4,2304,1,1",
        "convolution_window_shape": "11,2304,1,1",
        "convolution_raw_shape": "2304,8,1,1",
        "residual_node": "node_86",
        "attn_out_node": "ffn_inp-0",
    }
    if any(metadata.get(key) != value for key, value in required_metadata.items()):
        raise ValueError("source/prompt/state/graph binding differs")

    projection = tensor(stages, "projection_output", (2304, 8, 1, 1))
    window = tensor(stages, "conv_window", (11, 2304, 1, 1))
    weights = tensor(stages, "conv_weights", (4, 2304, 1, 1))
    conv_actual = tensor(stages, "conv_raw", (2304, 8, 1, 1))
    conv_reshaped = tensor(stages, "conv_reshaped", (2304, 8, 1, 1))
    residual_actual = tensor(stages, "conv_residual", (2304, 8, 1, 1))
    attn_out = tensor(stages, "attn_out", (2304, 8, 1, 1))
    if not np.array_equal(window[:, 3:], projection.T):
        raise AssertionError("causal convolution window does not end with projection output")
    if np.any(window[:, :3] != 0):
        raise AssertionError("initial-state convolution history is not zero in visit/slot 0")

    # Match the pinned GGML F32 scalar loop's left-to-right accumulation order.
    conv_ref = np.zeros((8, 2304), dtype=np.float32)
    for token in range(8):
        for channel in range(2304):
            total = np.float32(0.0)
            for tap in range(4):
                product = np.float32(window[channel, token + tap] * weights[channel, tap])
                total = np.float32(total + product)
            conv_ref[token, channel] = total
    conv_error = float(np.max(np.abs(conv_actual - conv_ref)))
    reshape_error = float(np.max(np.abs(conv_reshaped - conv_actual)))
    residual_ref = np.add(projection, conv_reshaped, dtype=np.float32)
    residual_error = float(np.max(np.abs(residual_actual - residual_ref)))
    scale = float.fromhex(metadata["attn_out_scale_hex"])
    attn_ref = np.multiply(residual_ref, np.float32(scale), dtype=np.float32)
    attn_error = float(np.max(np.abs(attn_out - attn_ref)))
    errors = [conv_error, reshape_error, residual_error, attn_error]
    if max(errors) > args.atol:
        raise AssertionError(f"post-convolution bridge error {max(errors)} exceeds {args.atol}")

    result = {
        "task": "P1.369",
        "result": "PASS layer-0 causal convolution and attn_out bridge",
        "model_sha256": args.model_sha256,
        "source_revision": SOURCE_REVISION,
        "position_ids": [0, 1, 2, 3, 4, 5, 6, 7],
        "capture_source_sha256": args.capture_source_sha256,
        "capture_binary_sha256": args.capture_binary_sha256,
        "upstream_inkling2_cpp_sha256": args.upstream_source_sha256,
        "capture_sha256": sha256_file(args.capture),
        "visit_index": 0,
        "state_slot": 0,
        "attention_projection_node": "node_75",
        "convolution_node": "node_84",
        "residual_node": "node_86",
        "attn_out_callback_node": "ffn_inp-0",
        "convolution_kernel": "GGML SSM_CONV F32 scalar, 4 taps, 2304 channels, 8 tokens",
        "initial_history_is_zero": True,
        "window_suffix_equals_projection_output_bitwise": True,
        "convolution_max_absolute_error_vs_ordered_f32": conv_error,
        "reshape_max_absolute_error": reshape_error,
        "residual_max_absolute_error_vs_f32": residual_error,
        "attn_out_max_absolute_error_vs_source_scale": attn_error,
        "absolute_tolerance": args.atol,
        "elements": 18432,
        "cpu_only": True,
        "full_runtime_claim": False,
        "performance_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"PASS P1.369; post-convolution max error {max(errors):.7g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
