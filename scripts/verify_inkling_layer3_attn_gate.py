#!/usr/bin/env python3
"""Validate the layer-3 gated-attention composition against scalar references."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import cast

import numpy as np
from verify_inkling_flash_attn import MODEL_SHA256, SOURCE_REVISION, parse_capture

SOURCE_FILE_SHA256 = "bd12e7d43fa1854de1545097524575e100fa5ad9b803c30afe701d7bcb65bce8"
STAGE_SHAPES = {
    "flash": (128, 24, 8, 1),
    "gate_input": (2304, 8, 1, 1),
    "gate_preact": (3072, 8, 1, 1),
    "gate_sigmoid": (3072, 8, 1, 1),
    "gated_attention": (3072, 8, 1, 1),
}
STAGE_METADATA_NODES = {
    "flash": "flash_node",
    "gate_input": "gate_input_node",
    "gate_preact": "gate_projection_node",
    "gate_sigmoid": "sigmoid_node",
    "gated_attention": "gated_node",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_gate_capture(
    path: Path,
) -> tuple[dict[str, str], dict[str, dict[str, object]]]:
    opener = gzip.open if path.suffix == ".gz" else open
    metadata: dict[str, str] = {}
    stages: dict[str, dict[str, object]] = {}
    current: dict[str, str] | None = None
    with opener(path, "rt", encoding="utf-8") as stream:
        if next(stream, "").rstrip("\n") != "format\tinkling-layer3-attn-gate-v1":
            raise ValueError("unsupported layer-3 attention gate capture format")
        for line_number, line in enumerate(stream, 2):
            key, separator, value = line.rstrip("\n").partition("\t")
            if not separator:
                raise ValueError(f"malformed gate capture at line {line_number}")
            if key == "stage":
                if current is not None:
                    stage_name = current["stage"]
                    if stage_name in stages:
                        raise ValueError(f"duplicate gate stage {stage_name}")
                    stages[stage_name] = _finish_stage(current, line_number)
                current = {"stage": value}
            elif (
                current is None
                or key.startswith("flash_callback_")
                or key
                in {
                    "gate_weight_name",
                    "flash_node",
                    "flash_bias_source",
                    "gate_input_node",
                    "gate_projection_node",
                    "sigmoid_node",
                    "gated_node",
                }
            ):
                if key in metadata:
                    raise ValueError(f"duplicate gate metadata {key}")
                metadata[key] = value
            else:
                if key in current:
                    raise ValueError(f"duplicate stage field {key}")
                current[key] = value
        if current is not None:
            stage_name = current["stage"]
            if stage_name in stages:
                raise ValueError(f"duplicate gate stage {stage_name}")
            stages[stage_name] = _finish_stage(current, line_number + 1)
    return metadata, stages


def _finish_stage(stage: dict[str, str], line_number: int) -> dict[str, object]:
    if set(stage) != {"stage", "node", "type", "shape", "values_hex"}:
        raise ValueError(f"tensor stage fields differ at line {line_number}")
    try:
        shape = tuple(int(dim) for dim in stage["shape"].split(","))
        values = np.fromiter(
            (float.fromhex(item) for item in stage["values_hex"].split(",")),
            dtype=np.float32,
        )
    except (KeyError, ValueError) as error:
        raise ValueError(f"invalid tensor stage at line {line_number}") from error
    if math.prod(shape) != values.size:
        raise ValueError(f"stage element count differs at line {line_number}")
    return {
        "node": stage["node"],
        "type": stage["type"],
        "shape": shape,
        "values": values.reshape(tuple(reversed(shape))),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--flash-capture", type=Path, required=True)
    parser.add_argument("--flash-validation", type=Path, required=True)
    parser.add_argument("--model-graph-source", type=Path, required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--capture-source-sha256", required=True)
    parser.add_argument("--capture-binary-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sigmoid-atol", type=float, default=1e-7)
    args = parser.parse_args()

    if args.model_sha256 != MODEL_SHA256:
        raise ValueError("model SHA-256 differs from the pinned Inkling artifact")
    source_hash = sha256_file(args.model_graph_source)
    if source_hash != SOURCE_FILE_SHA256:
        raise ValueError("pinned Inkling2 graph source differs")
    flash_hash = sha256_file(args.flash_capture)
    flash_validation = json.loads(args.flash_validation.read_text(encoding="utf-8"))
    if (
        flash_validation.get("task") != "P1.409"
        or flash_validation.get("capture_sha256") != flash_hash
    ):
        raise ValueError("P1.409 dense-attention trace identity differs")

    metadata, stages = parse_gate_capture(args.capture)
    if set(stages) != set(STAGE_SHAPES):
        raise ValueError(f"gate stages differ: {sorted(stages)}")
    if metadata.get("source_revision") != SOURCE_REVISION or (
        metadata.get("prompt_token_count") != "8"
        or metadata.get("position_ids") != "0,1,2,3,4,5,6,7"
        or metadata.get("visit") != "0"
        or metadata.get("slot") != "0"
        or metadata.get("flash_callback_requests") != "48"
        or metadata.get("flash_callback_observations") != "48"
        or metadata.get("gate_weight_name") != "blk.3.attn_gate.weight"
    ):
        raise ValueError("layer-3 source, prompt, callback or gate-weight identity differs")
    for name, expected_shape in STAGE_SHAPES.items():
        stage = stages[name]
        if stage["type"] != "f32" or stage["shape"] != expected_shape:
            raise ValueError(f"{name} type or shape differs: {stage['type']} {stage['shape']}")
        if stage["node"] != metadata.get(STAGE_METADATA_NODES[name]):
            raise ValueError(f"{name} graph node differs from capture metadata")
        if not np.isfinite(cast("np.ndarray", stage["values"])).all():
            raise ValueError(f"{name} contains a non-finite value")
    if not all(metadata.get(key) for key in STAGE_METADATA_NODES.values()):
        raise ValueError("layer-3 attention gate graph-node metadata is incomplete")

    flash_metadata, flash_visits = parse_capture(args.flash_capture)
    if (
        flash_metadata.get("format") != "inkling-layer3-flash-attn-capture-v1"
        or len(flash_visits) != 1
    ):
        raise ValueError("P1.409 capture does not contain one layer-3 attention visit")
    flash_record = flash_visits[0]["tensors"].get("output")
    if flash_record is None:
        raise ValueError("P1.409 layer-3 fused-attention output is missing")
    baseline_flash = cast("np.ndarray", flash_record["values"]).reshape(
        tuple(reversed(flash_record["shape"]))
    )
    current_flash = stages["flash"]["values"]
    if not np.array_equal(current_flash, baseline_flash):
        raise ValueError("same-prompt layer-3 attention output differs from P1.409")

    preactivation = stages["gate_preact"]["values"].reshape(8, 3072)  # type: ignore[attr-defined]
    captured_sigmoid = stages["gate_sigmoid"]["values"].reshape(8, 3072)  # type: ignore[attr-defined]
    flash = current_flash.reshape(8, 3072)  # type: ignore[attr-defined]
    captured_product = stages["gated_attention"]["values"].reshape(8, 3072)  # type: ignore[attr-defined]
    expected_sigmoid = (1.0 / (1.0 + np.exp(-preactivation.astype(np.float64)))).astype(np.float32)
    sigmoid_error = np.abs(captured_sigmoid - expected_sigmoid)
    if float(np.max(sigmoid_error)) > args.sigmoid_atol:
        raise AssertionError(f"gate sigmoid error exceeds tolerance: {np.max(sigmoid_error)}")
    expected_product = flash * captured_sigmoid
    product_error = np.abs(captured_product - expected_product)
    product_max_error = float(np.max(product_error))
    if product_max_error != 0.0:
        raise AssertionError(
            f"gated attention product is not bitwise reproducible: {product_max_error}"
        )

    result = {
        "task": "P1.410",
        "result": "PASS layer-3 gate sigmoid and gated-attention composition",
        "model_sha256": args.model_sha256,
        "source_revision": SOURCE_REVISION,
        "model_graph_source_sha256": source_hash,
        "capture_sha256": sha256_file(args.capture),
        "capture_source_sha256": args.capture_source_sha256,
        "capture_binary_sha256": args.capture_binary_sha256,
        "flash_reference_capture_sha256": flash_hash,
        "position_ids": list(range(8)),
        "visit": 0,
        "slot": 0,
        "graph_nodes": {
            key: metadata[key]
            for key in (
                "flash_node",
                "flash_bias_source",
                "gate_projection_node",
                "sigmoid_node",
                "gated_node",
            )
        },
        "flash_callback_requests": 48,
        "flash_callback_observations": 48,
        "gate_elements": int(captured_sigmoid.size),
        "sigmoid_max_absolute_error": float(np.max(sigmoid_error)),
        "sigmoid_absolute_tolerance": args.sigmoid_atol,
        "gated_product_max_absolute_error": product_max_error,
        "gated_product_bitwise_exact": True,
        "flash_matches_p1_395_bitwise": True,
        "quantized_gate_projection_oracle": False,
        "full_runtime_claim": False,
        "performance_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        "PASS P1.410; sigmoid max error "
        f"{result['sigmoid_max_absolute_error']:.6g}; gated product exact"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
