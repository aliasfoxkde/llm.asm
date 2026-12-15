#!/usr/bin/env python3
"""Validate the layer-0 Q6_K output projection against a same-run CPU capture."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import cast

import numpy as np
from ggml_q8_k import dequantize_q8_k, quantize_q8_k
from gguf_q6_k import decode_q6_k

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
EXPECTED_SHAPES = {
    "flash": (128, 24, 8, 1),
    "gate_input": (2304, 8, 1, 1),
    "gate_preact": (3072, 8, 1, 1),
    "gate_sigmoid": (3072, 8, 1, 1),
    "gated_attention": (3072, 8, 1, 1),
    "projection_input": (3072, 8, 1, 1),
    "projection_output": (2304, 8, 1, 1),
}
EXPECTED_NODES = {
    "flash": "node_69",
    "gate_input": "node_14",
    "gate_preact": "node_72",
    "gate_sigmoid": "node_73",
    "gated_attention": "node_74",
    "projection_input": "node_74",
    "projection_output": "node_75",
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
        if next(stream, "").rstrip("\n") != "format\tinkling-layer0-output-projection-v1":
            raise ValueError("unsupported layer-0 output projection trace")
        for line_number, line in enumerate(stream, 2):
            key, sep, value = line.rstrip("\n").partition("\t")
            if not sep:
                raise ValueError(f"malformed trace line {line_number}")
            if key == "stage":
                if current is not None:
                    stages[current["stage"]] = current  # type: ignore[assignment]
                current = {"stage": value}
            elif (
                key
                in {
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
                }
                or current is None
            ):
                if key in metadata:
                    raise ValueError(f"duplicate trace metadata {key}")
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--weight-payload", type=Path, required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--capture-source-sha256", required=True)
    parser.add_argument("--capture-binary-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--atol", type=float, default=5e-3)
    args = parser.parse_args()
    if args.model_sha256 != MODEL_SHA256 or args.capture_source_sha256 == "":
        raise ValueError("pinned model/source identity differs")
    metadata, stages = parse_capture(args.capture)
    if (
        metadata.get("source_revision") != SOURCE_REVISION
        or metadata.get("prompt_token_count") != "8"
        or metadata.get("position_ids") != "0,1,2,3,4,5,6,7"
        or metadata.get("visit") != "0"
        or metadata.get("slot") != "0"
        or metadata.get("flash_callback_requests") != "48"
        or metadata.get("flash_callback_observations") != "48"
    ):
        raise ValueError("fixed-prompt or flash callback contract differs")
    if set(stages) != set(EXPECTED_SHAPES):
        raise ValueError(f"capture stages differ: {sorted(stages)}")
    for name, shape in EXPECTED_SHAPES.items():
        stage = stages[name]
        if (
            stage["shape"] != shape
            or stage["node"] != EXPECTED_NODES[name]
            or stage["type"] != "f32"
        ):
            raise ValueError(f"captured graph tensor contract differs for {name}")
        if not np.isfinite(cast("np.ndarray", stage["values"])).all():
            raise ValueError(f"non-finite values in {name}")
    expected_graph = {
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
    }
    if any(metadata.get(key) != value for key, value in expected_graph.items()):
        raise ValueError("layer-0 graph weight/source binding differs")

    gated = stages["gated_attention"]["values"].reshape(8, 3072)  # type: ignore[attr-defined]
    projection_input = stages["projection_input"]["values"].reshape(8, 3072)  # type: ignore[attr-defined]
    if not np.array_equal(gated, projection_input):
        raise AssertionError("attention projection input is not the same-run gated product")
    actual = stages["projection_output"]["values"].reshape(8, 2304).astype(np.float64)  # type: ignore[attr-defined]
    raw = args.weight_payload.read_bytes()
    if len(raw) != 5_806_080:
        raise ValueError(f"active Q6_K payload has unexpected length {len(raw)}")
    weight = decode_q6_k(raw, (2304, 3072)).astype(np.float64)
    activations = np.stack(
        [dequantize_q8_k(quantize_q8_k(row), 3072) for row in projection_input]
    ).astype(np.float64)
    expected = activations @ weight.T
    errors = np.abs(actual - expected)
    max_error = float(errors.max())
    if max_error > args.atol:
        raise AssertionError(
            f"Q6_KxQ8_K dense F64 projection error {max_error} exceeds {args.atol}"
        )

    result = {
        "task": "P1.368",
        "result": "PASS same-run layer-0 Q6_K output projection",
        "model_sha256": args.model_sha256,
        "source_revision": SOURCE_REVISION,
        "position_ids": [0, 1, 2, 3, 4, 5, 6, 7],
        "capture_source_sha256": args.capture_source_sha256,
        "capture_binary_sha256": args.capture_binary_sha256,
        "capture_sha256": sha256_file(args.capture),
        "weight": "blk.0.attn_output.weight",
        "weight_type": "Q6_K (GGML type 14)",
        "weight_shape_gguf": [3072, 2304],
        "weight_payload_bytes": len(raw),
        "weight_payload_sha256": hashlib.sha256(raw).hexdigest(),
        "projection_input_equals_gated_attention_bitwise": True,
        "projection_input_sha256": hashlib.sha256(
            projection_input.astype("<f4", copy=False).tobytes()
        ).hexdigest(),
        "q8_k_activation_sha256": hashlib.sha256(
            b"".join(quantize_q8_k(row) for row in projection_input)
        ).hexdigest(),
        "dense_q6_k_q8_k_max_absolute_error": max_error,
        "dense_q6_k_q8_k_mean_absolute_error": float(errors.mean()),
        "absolute_tolerance": args.atol,
        "projection_elements": int(actual.size),
        "cpu_only": True,
        "performance_claim": False,
        "full_runtime_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"PASS P1.368; same-run input exact; Q6_KxQ8_K max error {max_error:.7g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
