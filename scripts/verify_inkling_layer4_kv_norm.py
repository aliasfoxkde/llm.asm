#!/usr/bin/env python3
"""Validate layer-4 residual convolution scaling, K clipping and V RMSNorm."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import gzip
from pathlib import Path

from verify_inkling_layer4_kv_conv import (
    MODEL_SHA256,
    MODEL_SOURCE_SHA256,
    SOURCE_REVISION,
    parse_stage,
    read_capture,
)

CPU_OPS_SHA256 = "15e3bf98d71c38a6485eea4531544b20820961c509525452baa4ac31d05a8ec9"
MODEL_FRAGMENTS = (
    "Kcur = clip(ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens), nullptr,           hparams.f_qk_clip);",
    "Vcur = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens), hparams.f_norm_rms_eps);",
    "return ggml_scale(ctx0, ggml_add(ctx0, cur, out), 1.0f/sqrtf((dynamic ? 2 : 1)*n_conv + 1));",
)
CPU_FRAGMENTS = (
    "const float scale = 1.0f/fmaxf(sqrtf(sum), eps);",
    "const float mean  = sum/ne00;",
    "const float scale = 1.0f/sqrtf(mean + eps);",
    "ggml_vec_scale_f32(ne00, y, scale);",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def capture_content_sha256(path: Path) -> str:
    opener = gzip.open if path.suffix == ".gz" else open
    digest = hashlib.sha256()
    with opener(path, "rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--p1422-validation", type=Path, required=True)
    parser.add_argument("--model-graph-source", type=Path, required=True)
    parser.add_argument("--cpu-ops-source", type=Path, required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.model_sha256 != MODEL_SHA256:
        raise ValueError("model identity differs from the pinned Inkling fixture")
    model_source_hash = sha256(args.model_graph_source)
    cpu_ops_hash = sha256(args.cpu_ops_source)
    if model_source_hash != MODEL_SOURCE_SHA256 or cpu_ops_hash != CPU_OPS_SHA256:
        raise ValueError("pinned Inkling graph or CPU operator source identity differs")
    model_source = args.model_graph_source.read_text(encoding="utf-8")
    cpu_source = args.cpu_ops_source.read_text(encoding="utf-8")
    if any(fragment not in model_source for fragment in MODEL_FRAGMENTS):
        raise ValueError("pinned model source no longer defines the K/V transform path")
    if any(fragment not in cpu_source for fragment in CPU_FRAGMENTS):
        raise ValueError("pinned CPU source no longer defines the audited arithmetic")

    prior = json.loads(args.p1422_validation.read_text(encoding="utf-8"))
    capture_hash = capture_content_sha256(args.capture)
    if prior.get("task") != "P1.422" or prior.get("capture_sha256") != capture_hash:
        raise ValueError("capture differs from the accepted P1.422 same-run trace")
    metadata, fields = read_capture(args.capture)
    if metadata.get("source_revision") != SOURCE_REVISION:
        raise ValueError("capture upstream revision differs")
    channels = 1024
    expected_shapes = {
        "layer4_k_projection_output": (channels, 8, 1, 1),
        "layer4_v_projection_output": (channels, 8, 1, 1),
        "layer4_k_conv_output": (channels, 8, 1, 1),
        "layer4_v_conv_output": (channels, 8, 1, 1),
        "layer4_k_output": (128, 8, 8, 1),
        "layer4_v_output": (128, 8, 8, 1),
    }
    stages = {
        name: parse_stage(name, fields[name], shape)
        for name, shape in expected_shapes.items()
    }
    conv_scale = f32(1.0 / math.sqrt(5.0))
    k_epsilon = float.fromhex(metadata["k_clip_epsilon_hex"])
    k_clip_scale = float.fromhex(metadata["k_clip_scale_hex"])
    v_epsilon = float.fromhex(metadata["v_rms_epsilon_hex"])
    errors = {"k": 0.0, "v": 0.0}
    clipped_head_rows = 0
    for kind in ("k", "v"):
        projection = stages[f"layer4_{kind}_projection_output"]
        convolution = stages[f"layer4_{kind}_conv_output"]
        output = stages[f"layer4_{kind}_output"]
        for token in range(8):
            for head in range(8):
                offset = token * channels + head * 128
                row = [
                    f32(
                        f32(
                            projection[offset + feature] + convolution[offset + feature]
                        )
                        * conv_scale
                    )
                    for feature in range(128)
                ]
                sum_squares = 0.0
                for value in row:
                    sum_squares += f32(value * value)
                if kind == "k":
                    row_norm = f32(math.sqrt(sum_squares))
                    denominator = max(row_norm, k_epsilon)
                    inverse_norm = f32(1.0 / denominator)
                    if row_norm > k_epsilon:
                        clipped_head_rows += 1
                    expected = [
                        f32(f32(value * inverse_norm) * k_clip_scale) for value in row
                    ]
                else:
                    mean_square = f32(sum_squares / 128)
                    root = f32(math.sqrt(f32(mean_square + v_epsilon)))
                    inverse_rms = f32(1.0 / root)
                    expected = [f32(value * inverse_rms) for value in row]
                for actual, reference in zip(
                    output[offset : offset + 128], expected, strict=True
                ):
                    errors[kind] = max(errors[kind], abs(actual - reference))

    if errors["k"] > 3e-6:
        raise ValueError(f"K L2 clipping mismatch: {errors['k']}")
    if errors["v"] > 2e-6:
        raise ValueError(f"V RMSNorm mismatch: {errors['v']}")
    result = {
        "task": "P1.423",
        "result": "PASS layer-4 residual convolution, K clip and V RMSNorm",
        "model_sha256": args.model_sha256,
        "source_revision": SOURCE_REVISION,
        "model_graph_source_sha256": model_source_hash,
        "cpu_ops_source_sha256": cpu_ops_hash,
        "capture_sha256": capture_hash,
        "p1422_validation_sha256": sha256(args.p1422_validation),
        "static_convolution_residual_scale": conv_scale,
        "k_clip_threshold": k_clip_scale,
        "v_rms_norm_epsilon": v_epsilon,
        "k_clip_head_rows_checked": 64,
        "k_clip_head_rows_above_threshold": clipped_head_rows,
        "k_l2_clip_max_absolute_error": errors["k"],
        "v_rms_norm_max_absolute_error": errors["v"],
        "callback_values_checked": 16384,
        "full_runtime_claim": False,
        "performance_claim": False,
        "cache_writeback_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("PASS P1.423; residual scaling, K clipping and V RMSNorm validated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
