#!/usr/bin/env python3
"""Validate the positioned layer-3 FFN post-convolution and residual bridge."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import struct
from pathlib import Path

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
MODEL_SOURCE_SHA256 = "bd12e7d43fa1854de1545097524575e100fa5ad9b803c30afe701d7bcb65bce8"
STAGE_SHAPES = {
    "moe_output": (2304, 8, 1, 1),
    "ffn_input": (2304, 8, 1, 1),
    "conv_window": (11, 2304, 1, 1),
    "conv_weights": (4, 2304, 1, 1),
    "conv_raw": (2304, 8, 1, 1),
    "conv_reshaped": (2304, 8, 1, 1),
    "ffn_out": (2304, 8, 1, 1),
    "l_out": (2304, 8, 1, 1),
}
SOURCE_FRAGMENTS = (
    "const int64_t n_conv       = hparams.n_shortconv_l_cache;",
    "ggml_tensor * past = ggml_view_3d(ctx0, history, n_conv - 1, n_channels, n_seqs,",
    "ggml_tensor * x = ggml_transpose(ctx0, ggml_reshape_3d(ctx0, cur, n_channels, n_seq_tokens, n_seqs));",
    "ggml_tensor * out = ggml_ssm_conv(ctx0, x, weight);",
    "return ggml_scale(ctx0, ggml_add(ctx0, cur, out), 1.0f/sqrtf((dynamic ? 2 : 1)*n_conv + 1));",
    "cur = convolve(cur, layer.ffn_post_conv, nullptr, state, history, recr, 2*n_embd_k_gqa + n_embd);",
    'cb(cur, "ffn_out", il);',
    "cur = ggml_add(ctx0, ffn_inp, cur);",
    'cb(cur, "l_out", il);',
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def capture_content_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_capture(path: Path) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as source:
        lines = source.read().splitlines()
    metadata: dict[str, str] = {}
    stages: dict[str, dict[str, str]] = {}
    metadata_keys = {
        "conv_taps",
        "conv_channels",
        "ffn_out_scale_hex",
        "conv_weight_name",
        "ffn_out_op",
        "ffn_out_src0",
        "ffn_out_add_src0",
        "ffn_out_add_src1",
    }
    index = 0
    while index < len(lines):
        key, _, value = lines[index].partition("\t")
        if key == "stage":
            name = value
            fields: dict[str, str] = {}
            index += 1
            while index < len(lines) and not lines[index].startswith("stage\t"):
                field, separator, content = lines[index].partition("\t")
                if not separator:
                    raise ValueError(f"malformed trace line in stage {name}")
                if field in metadata_keys:
                    metadata[field] = content
                else:
                    fields[field] = content
                index += 1
            stages[name] = fields
            continue
        if key and value:
            metadata[key] = value
        index += 1
    return metadata, stages


def parse_stage(name: str, fields: dict[str, str]) -> list[float]:
    shape = tuple(int(value) for value in fields["shape"].split(","))
    if shape != STAGE_SHAPES[name] or fields.get("type") != "f32":
        raise ValueError(f"{name} F32 shape differs: {shape}")
    values = [float.fromhex(value) for value in fields["values_hex"].split(",")]
    if len(values) != math.prod(shape) or not all(
        math.isfinite(value) for value in values
    ):
        raise ValueError(f"{name} element count or finite-value check failed")
    return values


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--model-graph-source", type=Path, required=True)
    parser.add_argument("--moe-ffn-capture", type=Path, required=True)
    parser.add_argument("--moe-ffn-validation", type=Path, required=True)
    parser.add_argument("--ffn-input-join-capture", type=Path, required=True)
    parser.add_argument("--ffn-input-join-validation", type=Path, required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--capture-source-sha256", required=True)
    parser.add_argument("--capture-binary-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.model_sha256 != MODEL_SHA256:
        raise ValueError("model identity differs from the pinned Inkling fixture")
    source_hash = sha256(args.model_graph_source)
    if source_hash != MODEL_SOURCE_SHA256:
        raise ValueError("pinned Inkling graph source identity differs")
    source = args.model_graph_source.read_text(encoding="utf-8")
    if any(fragment not in source for fragment in SOURCE_FRAGMENTS):
        raise ValueError(
            "pinned source no longer defines the audited FFN convolution path"
        )

    metadata, stage_fields = read_capture(args.capture)
    expected_metadata = {
        "format": "inkling-layer3-ffn-post-conv-v1",
        "source_revision": SOURCE_REVISION,
        "prompt": "What is 1 + 1?",
        "prompt_token_count": "8",
        "position_ids": "0,1,2,3,4,5,6,7",
        "visit": "0",
        "slot": "0",
        "conv_taps": "4",
        "conv_channels": "2304",
        "conv_weight_name": "blk.3.ffn_post_conv.weight",
        "ffn_out_op": "SCALE",
    }
    if any(metadata.get(key) != value for key, value in expected_metadata.items()):
        raise ValueError(
            "trace prompt, positions, weight or graph node identity differs"
        )
    if (
        not metadata.get("ffn_out_src0", "").startswith("node_")
        or metadata.get("ffn_out_add_src0") != "ffn_moe_out-3"
        or not metadata.get("ffn_out_add_src1", "").endswith(" (reshaped)")
    ):
        raise ValueError("FFN output graph inputs differ from the captured layer-3 stages")
    if set(stage_fields) != set(STAGE_SHAPES):
        raise ValueError("FFN convolution capture stage set differs")
    stages = {name: parse_stage(name, fields) for name, fields in stage_fields.items()}
    moe_metadata, moe_fields = read_capture(args.moe_ffn_capture)
    if moe_metadata.get("format") != "inkling-layer3-moe-ffn-v1":
        raise ValueError("P1.416 MoE output trace identity differs")
    moe_validation = json.loads(args.moe_ffn_validation.read_text(encoding="utf-8"))
    if moe_validation.get("task") != "P1.416" or moe_validation.get("capture_sha256") != capture_content_sha256(args.moe_ffn_capture):
        raise ValueError("P1.416 MoE capture identity differs")
    prior_moe_output = parse_stage("moe_output", moe_fields["moe_output"])
    if stages["moe_output"] != prior_moe_output:
        raise ValueError("post-convolution MoE input differs from P1.416 output")
    ffn_input_validation = json.loads(args.ffn_input_join_validation.read_text(encoding="utf-8"))
    if ffn_input_validation.get("task") != "P1.413" or ffn_input_validation.get("capture_sha256") != capture_content_sha256(args.ffn_input_join_capture):
        raise ValueError("P1.413 FFN input capture identity differs")
    _, ffn_input_fields = read_capture(args.ffn_input_join_capture)
    prior_ffn_input = parse_stage("ffn_input", ffn_input_fields["ffn_inp"])
    if stages["ffn_input"] != prior_ffn_input:
        raise ValueError("FFN residual input differs from P1.413 bridge output")
    moe_output = stages["moe_output"]
    ffn_input = stages["ffn_input"]
    window = stages["conv_window"]
    weights = stages["conv_weights"]
    conv_actual = stages["conv_raw"]
    conv_reshaped = stages["conv_reshaped"]
    ffn_out = stages["ffn_out"]
    layer_out = stages["l_out"]

    for channel in range(2304):
        if any(window[channel * 11 + tap] != 0.0 for tap in range(3)):
            raise ValueError("initial-state FFN convolution history is not zero")
        for token in range(8):
            if window[channel * 11 + token + 3] != moe_output[token * 2304 + channel]:
                raise ValueError(
                    "FFN convolution window suffix differs from MoE output"
                )

    conv_reference: list[float] = []
    conv_error = 0.0
    for token in range(8):
        for channel in range(2304):
            total = 0.0
            for tap in range(4):
                product = f32(
                    window[channel * 11 + token + tap] * weights[channel * 4 + tap]
                )
                total = f32(total + product)
            conv_reference.append(total)
            conv_error = max(
                conv_error, abs(conv_actual[token * 2304 + channel] - total)
            )
    if conv_error != 0.0 or conv_reshaped != conv_actual:
        raise ValueError(
            "ordered F32 convolution or reshape does not match the captured result"
        )

    scale = float.fromhex(metadata["ffn_out_scale_hex"])
    expected_scale = f32(1.0 / math.sqrt(5.0))
    if scale != expected_scale:
        raise ValueError(
            "FFN post-convolution scale differs from four-tap source formula"
        )
    expected_ffn_out = [
        f32(f32(source + conv) * scale)
        for source, conv in zip(moe_output, conv_reference, strict=True)
    ]
    if ffn_out != expected_ffn_out:
        raise ValueError(
            "FFN post-convolution output differs from ordered source arithmetic"
        )
    expected_layer_out = [
        f32(source + ffn) for source, ffn in zip(ffn_input, ffn_out, strict=True)
    ]
    if layer_out != expected_layer_out:
        raise ValueError("layer output differs from the FFN residual addition")

    result = {
        "task": "P1.417",
        "result": "PASS layer-3 FFN post-convolution and l_out residual",
        "model_sha256": args.model_sha256,
        "source_revision": SOURCE_REVISION,
        "model_graph_source_sha256": source_hash,
        "capture_sha256": sha256(args.capture),
        "capture_source_sha256": args.capture_source_sha256,
        "capture_binary_sha256": args.capture_binary_sha256,
        "moe_ffn_capture_sha256": capture_content_sha256(args.moe_ffn_capture),
        "ffn_input_join_capture_sha256": capture_content_sha256(args.ffn_input_join_capture),
        "moe_output_matches_p1_416_bitwise": True,
        "ffn_input_matches_p1_413_bitwise": True,
        "position_ids": [0, 1, 2, 3, 4, 5, 6, 7],
        "visit_index": 0,
        "state_slot": 0,
        "convolution_taps": 4,
        "channels": 2304,
        "tokens": 8,
        "initial_history_is_zero": True,
        "window_suffix_matches_moe_output_bitwise": True,
        "ordered_f32_convolution_max_absolute_error": conv_error,
        "reshape_bitwise_equal": True,
        "ffn_out_scale": scale,
        "ffn_out_ordered_arithmetic_bitwise_equal": True,
        "l_out_residual_bitwise_equal": True,
        "full_runtime_claim": False,
        "performance_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("PASS P1.417; FFN convolution, scaled output and l_out residual validated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
