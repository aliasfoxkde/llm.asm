#!/usr/bin/env python3
"""Validate layer-4 K/V short-convolution windows and outputs."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import struct
from pathlib import Path

from verify_inkling_layer4_qkv_projections import read_trace as read_qkv_trace

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
MODEL_SOURCE_SHA256 = "bd12e7d43fa1854de1545097524575e100fa5ad9b803c30afe701d7bcb65bce8"
TRAILING_METADATA_KEYS = {
    "k_v_inputs_share_q_input",
    "k_conv_weight_name",
    "v_conv_weight_name",
    "conv_taps",
    "conv_channels",
    "k_output_op",
    "k_l2_norm_op",
    "v_output_op",
    "k_clip_epsilon_hex",
    "k_clip_scale_hex",
    "v_rms_epsilon_hex",
    "k_output_depends_on_layer4_projection_and_convolution",
    "v_output_depends_on_layer4_projection_and_convolution",
}
SOURCE_FRAGMENTS = (
    "ggml_tensor * Kcur = convolve(build_lora_mm(layer.wk, inputs[1]), layer.attn_k_conv,",
    "ggml_tensor * Vcur = convolve(build_lora_mm(layer.wv, inputs[2]), layer.attn_v_conv,",
    "is_swa ? nullptr : build_lora_mm(layer.attn_k_conv_proj, inputs[1]), state, history, recr, 0);",
    "is_swa ? nullptr : build_lora_mm(layer.attn_v_conv_proj, inputs[2]), state, history, recr, n_embd_k_gqa);",
    "ggml_tensor * past = ggml_view_3d(ctx0, history, n_conv - 1, n_channels, n_seqs,",
    "ggml_tensor * out = ggml_ssm_conv(ctx0, x, weight);",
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


def read_capture(path: Path) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    opener = gzip.open if path.suffix == ".gz" else open
    metadata: dict[str, str] = {}
    stages: dict[str, dict[str, str]] = {}
    with opener(path, "rt", encoding="utf-8") as source:
        lines = source.read().splitlines()
    index = 0
    while index < len(lines):
        key, separator, value = lines[index].partition("\t")
        if key == "stage":
            fields: dict[str, str] = {}
            index += 1
            while index < len(lines) and not lines[index].startswith("stage\t"):
                field, field_separator, content = lines[index].partition("\t")
                if not field_separator:
                    raise ValueError(f"malformed stage field {field!r}")
                fields[field] = content
                index += 1
            for field in TRAILING_METADATA_KEYS:
                if field in fields:
                    metadata[field] = fields.pop(field)
            if value in stages:
                raise ValueError(f"duplicate stage {value}")
            stages[value] = fields
            continue
        if separator and value:
            metadata[key] = value
        index += 1
    return metadata, stages


def parse_stage(
    name: str, fields: dict[str, str], expected_shape: tuple[int, ...]
) -> list[float]:
    shape = tuple(int(value) for value in fields["shape"].split(","))
    if shape != expected_shape or fields.get("type") != "f32":
        raise ValueError(f"{name} tensor type or shape differs: {shape}")
    values = [float.fromhex(value) for value in fields["values_hex"].split(",")]
    if len(values) != math.prod(shape) or not all(map(math.isfinite, values)):
        raise ValueError(f"{name} element count or finite-value check failed")
    return values


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def validate_conv(
    name: str,
    projection: list[float],
    window: list[float],
    weights: list[float],
    output: list[float],
    channels: int,
) -> float:
    taps = 4
    history = taps - 1
    error = 0.0
    for channel in range(channels):
        base = channel * (history + 8)
        if any(window[base + tap] != 0.0 for tap in range(history)):
            raise ValueError(f"{name} initial recurrent history is not zero")
        for token in range(8):
            if window[base + history + token] != projection[token * channels + channel]:
                raise ValueError(
                    f"{name} convolution window suffix differs from projection"
                )
    for token in range(8):
        for channel in range(channels):
            total = 0.0
            for tap in range(taps):
                activation = window[channel * (history + 8) + token + tap]
                weight = weights[channel * taps + tap]
                total = f32(total + f32(activation * weight))
            error = max(error, abs(output[token * channels + channel] - total))
    if error != 0.0:
        raise ValueError(f"{name} ordered F32 convolution mismatch: {error}")
    return error


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--qkv-capture", type=Path, required=True)
    parser.add_argument("--qkv-validation", type=Path, required=True)
    parser.add_argument("--model-graph-source", type=Path, required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--capture-source-sha256", required=True)
    parser.add_argument("--capture-binary-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.model_sha256 != MODEL_SHA256:
        raise ValueError("model identity differs from the pinned Inkling fixture")
    model_source_hash = sha256(args.model_graph_source)
    if model_source_hash != MODEL_SOURCE_SHA256:
        raise ValueError("pinned Inkling graph source identity differs")
    source = args.model_graph_source.read_text(encoding="utf-8")
    if any(fragment not in source for fragment in SOURCE_FRAGMENTS):
        raise ValueError(
            "pinned source no longer defines the audited K/V convolution path"
        )

    metadata, stage_fields = read_capture(args.capture)
    expected_metadata = {
        "format": "inkling-layer4-kv-conv-v1",
        "source_revision": SOURCE_REVISION,
        "prompt": "What is 1 + 1?",
        "prompt_token_count": "8",
        "position_ids": "0,1,2,3,4,5,6,7",
        "visit": "0",
        "slot": "0",
        "k_v_inputs_share_q_input": "true",
        "k_conv_weight_name": "blk.4.attn_k_conv.weight",
        "v_conv_weight_name": "blk.4.attn_v_conv.weight",
        "conv_taps": "4",
        "conv_channels": "1024",
        "k_output_depends_on_layer4_projection_and_convolution": "true",
        "v_output_depends_on_layer4_projection_and_convolution": "true",
    }
    if any(metadata.get(key) != value for key, value in expected_metadata.items()):
        raise ValueError(
            "trace prompt, positions, convolution weights or graph mapping differs"
        )
    channels = int(metadata["conv_channels"])
    shapes = {
        "layer4_k_projection_input": (2304, 8, 1, 1),
        "layer4_v_projection_input": (2304, 8, 1, 1),
        "layer4_k_projection_output": (channels, 8, 1, 1),
        "layer4_v_projection_output": (channels, 8, 1, 1),
        "layer4_k_conv_window": (11, channels, 1, 1),
        "layer4_v_conv_window": (11, channels, 1, 1),
        "layer4_k_conv_weights": (4, channels, 1, 1),
        "layer4_v_conv_weights": (4, channels, 1, 1),
        "layer4_k_conv_output": (channels, 8, 1, 1),
        "layer4_v_conv_output": (channels, 8, 1, 1),
        "layer4_k_output": (128, 8, 8, 1),
        "layer4_v_output": (128, 8, 8, 1),
    }
    if set(stage_fields) != set(shapes):
        raise ValueError("layer-4 K/V capture stage set differs")
    stages = {
        name: parse_stage(name, stage_fields[name], shape)
        for name, shape in shapes.items()
    }
    qkv_metadata, qkv_stages = read_qkv_trace(args.qkv_capture)
    qkv_validation = json.loads(args.qkv_validation.read_text(encoding="utf-8"))
    if (qkv_validation.get("task") != "P1.420" or
            qkv_validation.get("capture_sha256") != capture_content_sha256(args.qkv_capture) or
            qkv_validation.get("model_sha256") != args.model_sha256):
        raise ValueError("P1.420 Q/K/V capture identity differs")
    if qkv_metadata.get("format") != "inkling-layer4-qkv-projection-v1":
        raise ValueError("P1.420 Q/K/V projection capture identity differs")
    for projection in ("k", "v"):
        for direction in ("input", "output"):
            stage_name = f"layer4_{projection}_projection_{direction}"
            previous = qkv_stages.get(stage_name)
            current = stages[stage_name]
            if (previous is None or tuple(previous["shape"]) != shapes[stage_name] or
                previous["type"] != "f32" or previous["values"].tolist() != current):
                raise ValueError(f"layer-4 {projection.upper()} {direction} differs from P1.420")
    if stages["layer4_k_projection_input"] != stages["layer4_v_projection_input"]:
        raise ValueError(
            "layer-4 K and V projection inputs differ despite shared SWA input"
        )
    k_error = validate_conv(
        "K",
        stages["layer4_k_projection_output"],
        stages["layer4_k_conv_window"],
        stages["layer4_k_conv_weights"],
        stages["layer4_k_conv_output"],
        channels,
    )
    v_error = validate_conv(
        "V",
        stages["layer4_v_projection_output"],
        stages["layer4_v_conv_window"],
        stages["layer4_v_conv_weights"],
        stages["layer4_v_conv_output"],
        channels,
    )
    expected_ops = {
        "k_output_op": "SCALE",
        "k_l2_norm_op": "L2_NORM",
        "v_output_op": "RMS_NORM",
    }
    if any(metadata.get(key) != value for key, value in expected_ops.items()):
        raise ValueError("layer-4 K/V post-convolution operator mapping differs")
    clip_epsilon = float.fromhex(metadata["k_clip_epsilon_hex"])
    clip_scale = float.fromhex(metadata["k_clip_scale_hex"])
    rms_epsilon = float.fromhex(metadata["v_rms_epsilon_hex"])
    if not all(map(math.isfinite, (clip_epsilon, clip_scale, rms_epsilon))) or (
        clip_epsilon <= 0.0 or clip_scale <= 0.0 or rms_epsilon <= 0.0
    ):
        raise ValueError("K clip or V RMSNorm epsilon is invalid")
    if clip_epsilon != clip_scale:
        raise ValueError("source K clipping epsilon and output scale differ")

    result = {
        "task": "P1.422",
        "result": "PASS layer-4 K/V short-convolution outputs",
        "model_sha256": args.model_sha256,
        "source_revision": SOURCE_REVISION,
        "model_graph_source_sha256": model_source_hash,
        "capture_sha256": capture_content_sha256(args.capture),
        "qkv_capture_sha256": sha256(args.qkv_capture),
        "capture_source_sha256": args.capture_source_sha256,
        "capture_binary_sha256": args.capture_binary_sha256,
        "position_ids": list(range(8)),
        "visit_index": 0,
        "state_slot": 0,
        "shared_qkv_input_bitwise_equal": True,
        "initial_k_history_zero": True,
        "initial_v_history_zero": True,
        "k_ordered_f32_convolution_max_absolute_error": k_error,
        "v_ordered_f32_convolution_max_absolute_error": v_error,
        "k_clip_epsilon": clip_epsilon,
        "k_clip_scale": clip_scale,
        "v_rms_norm_epsilon": rms_epsilon,
        "k_post_convolution_output_shape": list(shapes["layer4_k_output"]),
        "v_post_convolution_output_shape": list(shapes["layer4_v_output"]),
        "post_convolution_clip_and_norm_independently_validated": False,
        "full_runtime_claim": False,
        "performance_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("PASS P1.422; layer-4 K/V short-convolution paths validated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
