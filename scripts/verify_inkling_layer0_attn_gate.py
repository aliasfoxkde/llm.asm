#!/usr/bin/env python3
"""Validate the layer-0 Q5 gate, sigmoid and attention product against prior references."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import cast

import numpy as np
from verify_inkling_flash_attn import dense_reference, parse_capture

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
SOURCE_FILE_SHA256 = "bd12e7d43fa1854de1545097524575e100fa5ad9b803c30afe701d7bcb65bce8"
P174_Q5_TRACE_SHA256 = "6eee5f7bd0816da1966d980b93cd8955e5b496f7d2194ff49affb3d14a1c4438"
P174_GATE_ACTIVATION_SHA256 = "d4ea6aa9348b27dc47aa11a276e2f3bdcdebf2a70c18dac5921c15f9563ef924"

EXPECTED = {
    "flash": ("128,24,8,1", 24576),
    "gate_input": ("2304,8,1,1", 18432),
    "gate_preact": ("3072,8,1,1", 24576),
    "gate_sigmoid": ("3072,8,1,1", 24576),
    "gated_attention": ("3072,8,1,1", 24576),
}
EXPECTED_NODES = {
    "flash": "node_69",
    "gate_input": "node_14",
    "gate_preact": "node_72",
    "gate_sigmoid": "node_73",
    "gated_attention": "node_74",
}
LATE_METADATA = {
    "gate_weight_name",
    "flash_node",
    "flash_bias_source",
    "gate_projection_node",
    "sigmoid_node",
    "gated_node",
}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def parse_gate(path: Path) -> tuple[dict[str, str], dict[str, dict[str, object]]]:
    opener = gzip.open if path.suffix == ".gz" else open
    metadata: dict[str, str] = {}
    tensors: dict[str, dict[str, object]] = {}
    current: dict[str, object] | None = None
    with opener(path, "rt") as stream:
        if next(stream, "").rstrip("\n") != "format\tinkling-layer0-attn-gate-v1":
            raise ValueError("unsupported layer-0 gate trace format")
        for line_number, line in enumerate(stream, 2):
            key, separator, value = line.rstrip("\n").partition("\t")
            if not separator:
                raise ValueError(f"malformed gate trace at line {line_number}")
            if key == "stage":
                if current is not None:
                    tensors[cast("str", current["stage"])] = {
                        "node": current["node"],
                        "type": current["type"],
                        "shape": current["shape"],
                        "values": current["values"],
                    }
                current = {"stage": value}
            elif key.startswith("flash_callback_") or key in LATE_METADATA or current is None:
                if key in metadata:
                    raise ValueError(f"duplicate gate metadata {key}")
                metadata[key] = value
            else:
                if key in current:
                    raise ValueError(f"duplicate stage field {key}")
                current[key] = value
                if key == "values_hex":
                    shape = tuple(int(dim) for dim in cast("str", current["shape"]).split(","))
                    values = np.fromiter(
                        (float.fromhex(item) for item in value.split(",")), dtype=np.float32
                    )
                    if math.prod(shape) != values.size:
                        raise ValueError(f"element count differs for {current['stage']}")
                    current["shape"] = shape
                    current["values"] = values
    if current is not None:
        tensors[cast("str", current["stage"])] = {
            "node": current["node"],
            "type": current["type"],
            "shape": current["shape"],
            "values": current["values"],
        }
    return metadata, tensors


def q5_gate_record(path: Path) -> tuple[dict[str, str], dict[str, str]]:
    header: dict[str, str] = {}
    record: dict[str, str] | None = None
    with path.open() as stream:
        if stream.readline().rstrip("\n") != "format\tinkling-q5-projection-traces-v1":
            raise ValueError("unsupported P1.174 Q5 trace format")
        for line in stream:
            key, separator, value = line.rstrip("\n").partition("\t")
            if not separator:
                raise ValueError("malformed P1.174 Q5 trace")
            if key == "record_start":
                record = {}
            elif record is None:
                header[key] = value
            else:
                record[key] = value
                if key == "projection_hex":
                    if record.get("weight_name") == "blk.0.attn_gate.weight":
                        return header, record
                    record = None
    raise ValueError("P1.174 trace is missing the layer-0 gate projection")


def tensor_array(tensors: dict[str, dict[str, object]], stage: str) -> np.ndarray:
    record = tensors[stage]
    if record["type"] != "f32" or not np.isfinite(cast("np.ndarray", record["values"])).all():
        raise ValueError(f"{stage} is not finite F32")
    return cast("np.ndarray", record["values"]).reshape(
        tuple(reversed(cast("tuple[int, ...]", record["shape"])))
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--flash-capture", type=Path, required=True)
    parser.add_argument("--flash-validation", type=Path, required=True)
    parser.add_argument("--q5-trace", type=Path, required=True)
    parser.add_argument("--q5-validation", type=Path, required=True)
    identity = parser.add_mutually_exclusive_group(required=True)
    identity.add_argument("--model", type=Path)
    identity.add_argument("--model-sha256")
    source_identity = parser.add_mutually_exclusive_group(required=True)
    source_identity.add_argument("--source-file", type=Path)
    source_identity.add_argument("--source-sha256")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--atol", type=float, default=2e-5)
    args = parser.parse_args()
    model_hash = digest(args.model) if args.model else args.model_sha256
    source_hash = digest(args.source_file) if args.source_file else args.source_sha256
    if model_hash != MODEL_SHA256 or source_hash != SOURCE_FILE_SHA256:
        raise ValueError("pinned model/source hash differs")
    metadata, tensors = parse_gate(args.capture)
    if (
        metadata.get("source_revision") != SOURCE_REVISION
        or metadata.get("prompt_token_count") != "8"
        or metadata.get("position_ids") != "0,1,2,3,4,5,6,7"
        or metadata.get("visit") != "0"
        or metadata.get("slot") != "0"
        or metadata.get("flash_callback_requests") != "48"
        or metadata.get("flash_callback_observations") != "48"
    ):
        raise ValueError("layer-0 prompt, visit or callback-coverage contract differs")
    if set(tensors) != set(EXPECTED):
        raise ValueError(f"gate capture stages differ: {sorted(tensors)}")
    for name, (shape, count) in EXPECTED.items():
        tensor = tensors[name]
        if (
            tensor["shape"] != tuple(int(dim) for dim in shape.split(","))
            or tensor["values"].size != count  # type: ignore[attr-defined]
        ):
            raise ValueError(f"{name} type/shape/count differs")
        if tensor["node"] != EXPECTED_NODES[name]:
            raise ValueError(f"{name} graph node differs: {tensor['node']}")
    expected_metadata = {
        "gate_weight_name": "blk.0.attn_gate.weight",
        "flash_node": "node_69",
        "flash_bias_source": "node_68",
        "gate_projection_node": "node_72",
        "sigmoid_node": "node_73",
        "gated_node": "node_74",
    }
    if any(metadata.get(key) != value for key, value in expected_metadata.items()):
        raise ValueError("layer-0 gate graph metadata differs")

    q5_validation = json.loads(args.q5_validation.read_text())
    flash_validation = json.loads(args.flash_validation.read_text())
    if (
        q5_validation.get("model_sha256") != model_hash
        or q5_validation.get("pinned_llama_cpp_revision") != SOURCE_REVISION
        or digest(args.q5_trace) != P174_Q5_TRACE_SHA256
        or q5_validation.get("trace_sha256") != P174_Q5_TRACE_SHA256
    ):
        raise ValueError("prior P1.174 gate projection evidence identity differs")
    if (
        flash_validation.get("model_sha256") != model_hash
        or flash_validation.get("source_file_sha256") != source_hash
        or flash_validation.get("capture_sha256") != digest(args.flash_capture)
    ):
        raise ValueError("prior P1.366 dense attention capture identity differs")
    q5_header, prior_gate = q5_gate_record(args.q5_trace)
    if (
        q5_header.get("prompt_token_count") != "8"
        or prior_gate.get("weight_name") != "blk.0.attn_gate.weight"
        or prior_gate.get("input_width") != "2304"
        or prior_gate.get("output_width") != "3072"
    ):
        raise ValueError("prior layer-0 Q5 gate projection contract differs")
    prior_input = np.fromiter(
        (float.fromhex(x) for x in prior_gate["activation_hex"].split(",")), dtype=np.float32
    )
    prior_output = np.fromiter(
        (float.fromhex(x) for x in prior_gate["projection_hex"].split(",")), dtype=np.float32
    )
    gate_input = tensors["gate_input"]["values"].reshape((8, 2304))  # type: ignore[attr-defined]
    gate_preact = tensors["gate_preact"]["values"].reshape((8, 3072))  # type: ignore[attr-defined]
    gate_sigmoid = tensors["gate_sigmoid"]["values"].reshape((8, 3072))  # type: ignore[attr-defined]
    gated = tensors["gated_attention"]["values"].reshape((8, 3072))  # type: ignore[attr-defined]
    if gate_input.shape != (8, 2304) or gate_preact.shape != (8, 3072):
        raise ValueError("gate projection inputs do not use the captured eight-token layout")
    last_input = gate_input[-1]
    input_hash = hashlib.sha256(last_input.astype("<f4", copy=False).tobytes()).hexdigest()
    if input_hash != P174_GATE_ACTIVATION_SHA256 or not np.array_equal(last_input, prior_input):
        raise ValueError("layer-0 gate activation does not match the accepted P1.174 fixture")
    gate_projection_error = float(np.max(np.abs(gate_preact[-1] - prior_output)))
    if gate_projection_error > args.atol:
        raise AssertionError(
            f"same-run gate projection differs from P1.174: {gate_projection_error}"
        )

    sigmoid_ref = (1.0 / (1.0 + np.exp(-gate_preact.astype(np.float64)))).astype(np.float32)
    sigmoid_error = float(np.max(np.abs(gate_sigmoid - sigmoid_ref)))
    flash_actual = tensor_array(tensors, "flash")[0]
    flash_metadata, flash_visits = parse_capture(args.flash_capture)
    if flash_metadata.get("source_revision") != SOURCE_REVISION or len(flash_visits) != 1:
        raise ValueError("P1.366 dense-attention capture identity differs")
    flash_dense = dense_reference(flash_visits[0])
    flash_error = float(np.max(np.abs(flash_actual - flash_dense)))
    gated_ref = (
        flash_dense.reshape(8, 3072).astype(np.float64) * sigmoid_ref.astype(np.float64)
    ).astype(np.float32)
    gated_error = float(np.max(np.abs(gated - gated_ref)))
    if sigmoid_error > args.atol or flash_error > 5e-4 or gated_error > args.atol:
        raise AssertionError("layer-0 sigmoid/gated-attention arithmetic exceeded tolerance")

    result = {
        "task": "P1.367",
        "result": "PASS layer-0 gate and gated attention same-run composition",
        "model_sha256": model_hash,
        "source_revision": SOURCE_REVISION,
        "position_ids": [0, 1, 2, 3, 4, 5, 6, 7],
        "source_file_sha256": source_hash,
        "p174_q5_trace_sha256": P174_Q5_TRACE_SHA256,
        "gate_capture_sha256": digest(args.capture),
        "p174_gate_activation_sha256": input_hash,
        "p1366_flash_capture_sha256": flash_validation["capture_sha256"],
        "visit_index": 0,
        "state_slot": 0,
        "flash_callback_requests": 48,
        "flash_callback_observations": 48,
        "gate_projection_last_token_max_absolute_error_vs_p174": gate_projection_error,
        "sigmoid_max_absolute_error_vs_f64": sigmoid_error,
        "flash_max_absolute_error_vs_p1366_dense_reference": flash_error,
        "gated_attention_max_absolute_error_vs_dense_times_sigmoid": gated_error,
        "absolute_tolerance": args.atol,
        "elements": 24576,
        "full_runtime_claim": False,
        "performance_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"PASS P1.367 layer-0 gate/product; max gated error {gated_error:.6g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
