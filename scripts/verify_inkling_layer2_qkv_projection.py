#!/usr/bin/env python3
"""Validate layer-2 Q/K/V outputs with the project's baseline-safe CPU paths."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import struct
import subprocess
from pathlib import Path
from typing import cast

import numpy as np
from ggml_q8_0 import dequantize_q8_0, quantize_q8_0
from ggml_q8_k import dequantize_q8_k, quantize_q8_k
from gguf_q5_k import decode_q5_k
from gguf_q6_k import decode_q6_k

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
PROJECTIONS = {
    "q": {"type": "q6_K", "type_id": 14, "rows": 3072, "bytes": 5806080, "mode": 6},
    "k": {"type": "q5_K", "type_id": 13, "rows": 1024, "bytes": 1622016, "mode": 5},
    "v": {"type": "q8_0", "type_id": 8, "rows": 1024, "bytes": 2506752, "mode": 8},
}
WIDTH = 2304
TOKENS = 8
Q8_K_BYTES = 9 * 292


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_trace(path: Path) -> tuple[dict[str, str], dict[str, dict[str, object]]]:
    opener = gzip.open if path.suffix == ".gz" else open
    metadata: dict[str, str] = {}
    stages: dict[str, dict[str, object]] = {}
    current: dict[str, str] | None = None
    with opener(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            key, separator, value = line.rstrip("\n").partition("\t")
            if not separator:
                raise ValueError(f"malformed capture at line {line_number}")
            if key == "stage":
                if current is not None:
                    finish_stage(stages, current)
                current = {"stage": value}
            elif current is None or key not in {"node", "type", "shape", "values_hex"}:
                if current is not None:
                    finish_stage(stages, current)
                    current = None
                if key in metadata:
                    raise ValueError(f"duplicate metadata key: {key}")
                metadata[key] = value
            else:
                if key in current:
                    raise ValueError(f"duplicate stage field: {key}")
                current[key] = value
        if current is not None:
            finish_stage(stages, current)
    return metadata, stages


def finish_stage(stages: dict[str, dict[str, object]], fields: dict[str, str]) -> None:
    if set(fields) != {"stage", "node", "type", "shape", "values_hex"}:
        raise ValueError(f"stage fields differ for {fields.get('stage')}")
    name = fields["stage"]
    if name in stages:
        raise ValueError(f"duplicate stage {name}")
    shape = tuple(int(item) for item in fields["shape"].split(","))
    values = np.fromiter(
        (float.fromhex(item) for item in fields["values_hex"].split(",")),
        dtype=np.float32,
    )
    if values.size != math.prod(shape) or not np.isfinite(values).all():
        raise ValueError(f"invalid values in stage {name}")
    stages[name] = {
        "node": fields["node"],
        "type": fields["type"],
        "shape": shape,
        "values": values,
    }


def run_project(
    runner: Path, mode: int, rows: int, weights: bytes, activation: np.ndarray
) -> tuple[np.ndarray, bytes]:
    if activation.shape != (WIDTH,) or not np.isfinite(activation).all():
        raise ValueError("projection activation shape or finite-value check failed")
    payload = (
        struct.pack("<IQ", rows, len(weights))
        + weights
        + np.asarray(activation, dtype="<f4").tobytes()
    )
    completed = subprocess.run(
        [str(runner), str(mode)], input=payload, capture_output=True, check=True, timeout=60
    )
    result = completed.stdout
    float_bytes = rows * 4
    expected_bytes = float_bytes + (Q8_K_BYTES if mode in (5, 6) else 0)
    if len(result) != expected_bytes:
        raise ValueError(f"runner returned {len(result)} bytes; expected {expected_bytes}")
    output = np.frombuffer(result[:float_bytes], dtype="<f4").copy()
    q8 = result[float_bytes:]
    if not np.isfinite(output).all():
        raise ValueError("assembly projection returned a non-finite result")
    return output, q8


def f64_projection(decoded: np.ndarray, activation: np.ndarray) -> np.ndarray:
    return np.asarray(
        np.sum(decoded.astype(np.float64) * activation.astype(np.float64), axis=1, dtype=np.float64)
    ).astype(np.float64)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--upstream-bridge", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--capture-source-sha256", required=True)
    parser.add_argument("--capture-binary-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.model_sha256 != MODEL_SHA256:
        raise ValueError("model identity differs from pinned Inkling fixture")
    if len(args.capture_source_sha256) != 64 or len(args.capture_binary_sha256) != 64:
        raise ValueError("capture source and binary SHA-256 identities are required")

    metadata, stages = read_trace(args.capture)
    if (
        metadata.get("format") != "inkling-layer2-qkv-projection-v1"
        or metadata.get("source_revision") != SOURCE_REVISION
        or metadata.get("prompt") != "What is 1 + 1?"
        or metadata.get("prompt_token_count") != "8"
        or metadata.get("position_ids") != "0,1,2,3,4,5,6,7"
        or metadata.get("visit") != "0"
        or metadata.get("slot") != "0"
    ):
        raise ValueError("Q/K/V capture fixture identity differs")
    expected_stages = {
        f"layer2_{key}_projection_{direction}"
        for key in PROJECTIONS
        for direction in ("input", "output")
    }
    if set(stages) != expected_stages:
        raise ValueError("Q/K/V projection stage set differs")

    bridge_metadata, bridge_stages = read_trace(args.upstream_bridge)
    if bridge_metadata.get("format") != "inkling-layer2-attention-bridge-v1":
        raise ValueError("P1.390 bridge capture identity differs")
    if set(bridge_stages) != {
        "layer1_l_out",
        "layer2_current_state_raw",
        "layer2_mix_states",
        "layer2_mix_queries",
        "layer2_mix_scores",
        "layer2_mix_probabilities",
        "layer2_mix_output",
        "layer2_q_norm_weight",
        "layer2_q_projection_input",
        "layer2_k_norm_weight",
        "layer2_k_projection_input",
        "layer2_v_norm_weight",
        "layer2_v_projection_input",
    }:
        raise ValueError("P1.390 bridge stage set differs")

    results: dict[str, object] = {}
    for key, contract in PROJECTIONS.items():
        weight_path = args.weights / f"{key}.bin"
        weight_payload = weight_path.read_bytes()
        if len(weight_payload) != contract["bytes"]:
            raise ValueError(f"{key.upper()} weight payload length differs")
        rows = int(contract["rows"])  # type: ignore[call-overload]
        expected_weight_metadata = {
            f"projection_{key}_weight_name": f"blk.2.attn_{key}.weight",
            f"projection_{key}_weight_type_id": str(contract["type_id"]),
            f"projection_{key}_weight_type": str(contract["type"]),
            f"projection_{key}_weight_shape": f"{WIDTH},{rows},1,1",
            f"projection_{key}_weight_bytes": str(contract["bytes"]),
            f"projection_{key}_payload_file": f"{key}.bin",
            f"projection_{key}_callback_requests": "1",
            f"projection_{key}_callback_observations": "1",
        }
        if any(metadata.get(name) != value for name, value in expected_weight_metadata.items()):
            raise ValueError(f"{key.upper()} weight metadata or callback coverage differs")

        input_stage = stages[f"layer2_{key}_projection_input"]
        output_stage = stages[f"layer2_{key}_projection_output"]
        bridge_input = bridge_stages[f"layer2_{key}_projection_input"]
        if (
            input_stage["shape"] != (WIDTH, TOKENS, 1, 1)
            or output_stage["shape"] != (rows, TOKENS, 1, 1)
            or input_stage["type"] != "f32"
            or output_stage["type"] != "f32"
            or bridge_input["shape"] != (WIDTH, TOKENS, 1, 1)
            or bridge_input["type"] != "f32"
            or not np.array_equal(
                cast("np.ndarray", input_stage["values"]),
                cast("np.ndarray", bridge_input["values"]),
            )
        ):
            raise ValueError(f"{key.upper()} projection graph boundary differs from P1.390")
        activations = cast("np.ndarray", input_stage["values"]).reshape(TOKENS, WIDTH)
        upstream = cast("np.ndarray", output_stage["values"]).reshape(TOKENS, rows)
        assembly_errors: list[float] = []
        upstream_errors: list[float] = []
        reference_errors: list[float] = []
        quantization_deltas: list[float] = []
        attribution_residuals: list[float] = []
        q8_hashes: list[str] = []

        if key == "q":
            decoded = decode_q6_k(weight_payload, (rows, WIDTH))
        elif key == "k":
            decoded = decode_q5_k(weight_payload, (rows, WIDTH))
        else:
            decoded = None

        for token in range(TOKENS):
            actual, packed = run_project(
                args.runner,
                int(cast("int", contract["mode"])),
                rows,
                weight_payload,
                activations[token],
            )
            if key in ("q", "k"):
                expected_packed = quantize_q8_k(activations[token])
                if packed != expected_packed:
                    raise ValueError(
                        f"{key.upper()} assembly Q8_K packing differs at token {token}"
                    )
                q8_hashes.append(sha256_bytes(packed))
                reference = f64_projection(decoded, dequantize_q8_k(packed, WIDTH))
                reference_error = np.abs(actual.astype(np.float64) - reference)
                if np.max(reference_error) > 5e-3:
                    raise ValueError(f"{key.upper()} projection differs from independent F64 dot")
                reference_errors.extend(reference_error.tolist())
                assembly_error = np.abs(
                    actual.astype(np.float64) - upstream[token].astype(np.float64)
                )
                if np.max(assembly_error) > 5e-3:
                    row = int(np.argmax(assembly_error))
                    raise ValueError(
                        f"{key.upper()} upstream parity error {assembly_error[row]} at row {row}"
                    )
                assembly_errors.extend(assembly_error.tolist())
            else:
                # The SAFE_CPU assembly path consumes F32 activations; upstream
                # GGML quantizes them to Q8_0 before its Q8_0 x Q8_0 dot.
                reference = f64_projection(
                    dequantize_q8_0(weight_payload, rows * WIDTH).reshape(rows, WIDTH),
                    activations[token],
                )
                reference_error = np.abs(actual.astype(np.float64) - reference)
                if np.max(reference_error) > 5e-3:
                    raise ValueError(
                        "V SAFE_CPU Q8_0 x F32 assembly differs from dense F64 reference"
                    )
                reference_errors.extend(reference_error.tolist())

                packed_activation = quantize_q8_0(activations[token])
                quantized_reference = f64_projection(
                    dequantize_q8_0(weight_payload, rows * WIDTH).reshape(rows, WIDTH),
                    dequantize_q8_0(packed_activation, WIDTH),
                )
                upstream_error = np.abs(quantized_reference - upstream[token].astype(np.float64))
                if np.max(upstream_error) > 5e-3:
                    row = int(np.argmax(upstream_error))
                    raise ValueError(
                        f"V upstream Q8_0 reference error {upstream_error[row]} at row {row}"
                    )
                upstream_errors.extend(upstream_error.tolist())
                assembly_error = np.abs(
                    actual.astype(np.float64) - upstream[token].astype(np.float64)
                )
                assembly_errors.extend(assembly_error.tolist())
                expected_delta = reference - quantized_reference
                observed_delta = actual.astype(np.float64) - upstream[token].astype(np.float64)
                attribution = np.abs(observed_delta - expected_delta)
                if np.max(attribution) > 1e-4:
                    raise ValueError(
                        "V assembly/upstream difference is not explained by "
                        "Q8_0 activation quantization"
                    )
                quantization_deltas.extend(np.abs(expected_delta).tolist())
                attribution_residuals.extend(attribution.tolist())

        results[key] = {
            "weight_name": f"blk.2.attn_{key}.weight",
            "weight_type": contract["type"],
            "weight_type_id": contract["type_id"],
            "weight_shape_gguf_order": [WIDTH, rows],
            "weight_payload_sha256": sha256_bytes(weight_payload),
            "callback_requests_and_observations": 1,
            "tokens": TOKENS,
            "output_count": TOKENS * rows,
            "assembly_upstream_max_absolute_error": max(assembly_errors),
            "independent_reference_max_absolute_error": max(reference_errors),
            "upstream_independent_reference_max_absolute_error": (
                max(upstream_errors) if upstream_errors else None
            ),
            "upstream_activation_quantization_delta_max_absolute": (
                max(quantization_deltas) if quantization_deltas else None
            ),
            "assembly_upstream_quantization_attribution_residual_max_absolute": (
                max(attribution_residuals) if attribution_residuals else None
            ),
            "assembly_q8_k_payload_sha256_by_token": q8_hashes,
        }

    result = {
        "task": "P1.391",
        "result": "PASS layer-2 Q/K/V projection inputs and outputs",
        "model_sha256": args.model_sha256,
        "source_revision": SOURCE_REVISION,
        "capture_sha256": hashlib.sha256(args.capture.read_bytes()).hexdigest(),
        "capture_source_sha256": args.capture_source_sha256,
        "capture_binary_sha256": args.capture_binary_sha256,
        "upstream_bridge_sha256": hashlib.sha256(args.upstream_bridge.read_bytes()).hexdigest(),
        "projections": results,
        "full_runtime_claim": False,
        "gpu_or_performance_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("PASS P1.391; layer-2 Q/K/V projection boundaries validated for 8 tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
