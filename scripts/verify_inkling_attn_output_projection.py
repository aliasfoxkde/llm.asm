#!/usr/bin/env python3
"""Compare Inkling layer-11 Q8_0 output projections with dense F64 matmul."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from ggml_q8_0 import dequantize_q8_0, quantize_q8_0
from gguf_q2_to_asmbin import GGML_Q8_0, GGUF

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
SLOTS = (11, 29, 41)
STAGES = {
    "flash",
    "gate_preact",
    "gate_sigmoid",
    "gated_attention",
    "projection_input",
    "projection_output",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_capture(path: Path) -> tuple[dict[str, str], list[dict[str, object]]]:
    opener = gzip.open if path.suffix == ".gz" else open
    metadata: dict[str, str] = {}
    visits: dict[int, dict[str, object]] = {}
    current: dict[str, object] | None = None
    current_index = -1
    with opener(path, "rt") as stream:
        if next(stream, "").rstrip("\n") != "format\tinkling-attn-output-projection-v1":
            raise ValueError("unsupported output-projection trace format")
        for line_number, line in enumerate(stream, 2):
            key, sep, value = line.rstrip("\n").partition("\t")
            if not sep:
                raise ValueError(f"malformed trace line {line_number}")
            if key == "visit":
                current_index = int(value)
                current = visits.setdefault(current_index, {"visit": current_index, "tensors": {}})
            elif key == "stage":
                current["stage"] = value  # type: ignore[index]
            elif key == "shape":
                current["shape"] = tuple(int(x) for x in value.split(","))  # type: ignore[index]
            elif key == "values_hex":
                shape = current["shape"]  # type: ignore[index]
                values = np.fromiter((float.fromhex(x) for x in value.split(",")), dtype=np.float32)
                if math.prod(shape) != values.size:  # type: ignore[arg-type]
                    raise ValueError(f"element count mismatch at visit {current_index}")
                current["tensors"][current["stage"]] = (shape, values)  # type: ignore[index]
            elif key in ("slot", "node"):
                current[key] = value  # type: ignore[index]
            elif current is None and key in ("source_revision", "prompt", "prompt_token_count"):
                metadata[key] = value
            else:
                raise ValueError(f"unexpected field {key} at line {line_number}")
    ordered = [visits[i] for i in sorted(visits)]
    if (
        metadata.get("source_revision") != SOURCE_REVISION
        or metadata.get("prompt_token_count") != "8"
    ):
        raise ValueError("source or prompt contract mismatch")
    if len(ordered) != 3:
        raise ValueError(f"expected three visits, found {len(ordered)}")
    return metadata, ordered


def matrix(values: tuple[tuple[int, ...], np.ndarray], shape: tuple[int, ...]) -> np.ndarray:
    ne, flat = values
    if ne[: len(shape)] != shape or any(dim != 1 for dim in ne[len(shape) :]):
        raise ValueError(f"expected GGML shape {shape}, found {ne}")
    array: np.ndarray = flat.reshape(tuple(reversed(ne)))
    while array.ndim > 2 and array.shape[0] == 1:
        array = array[0]
    return array


def validate(model_path: Path, visits: list[dict[str, object]], atol: float) -> dict[str, object]:
    model_hash = sha256_file(model_path)
    if model_hash != MODEL_SHA256:
        raise ValueError("pinned IQ3_S model SHA256 mismatch")
    gguf = GGUF(str(model_path))
    tensor = gguf.tensors["blk.11.attn_output.weight"]
    if (
        tensor["type"] != GGML_Q8_0
        or tensor["shape"] != (2304, 3072)
        or tensor["nbytes"] != 7_520_256
    ):
        raise ValueError("attention output Q8_0 tensor metadata differs from pinned contract")
    gguf.f.seek(tensor["start"])
    weight_payload = gguf.f.read(tensor["nbytes"])
    if len(weight_payload) != tensor["nbytes"]:
        raise ValueError("truncated attention-output Q8_0 payload")
    weight_payload_sha256 = hashlib.sha256(weight_payload).hexdigest()
    weight = gguf.read_f32("blk.11.attn_output.weight").astype(np.float64)
    results = []
    for i, visit in enumerate(visits):
        if visit.get("visit") != i or visit.get("slot") != str(SLOTS[i]):
            raise ValueError(f"visit/slot mismatch at index {i}")
        tensors = visit["tensors"]
        if set(tensors) != STAGES:  # type: ignore[call-overload]
            raise ValueError(f"incomplete projection capture at slot {SLOTS[i]}")
        x_source = matrix(tensors["projection_input"], (3072, 8)).astype(np.float32)  # type: ignore[index]
        actual = matrix(tensors["projection_output"], (2304, 8)).astype(np.float64)  # type: ignore[index]
        gated = matrix(tensors["gated_attention"], (3072, 8)).astype(np.float64)  # type: ignore[index]
        if not np.array_equal(x_source.astype(np.float64), gated):
            raise AssertionError(
                f"projection input differs from gated attention at slot {SLOTS[i]}"
            )
        x_q8 = np.stack([dequantize_q8_0(quantize_q8_0(row), 3072) for row in x_source])
        expected = x_q8.astype(np.float64) @ weight.T
        errors = np.abs(actual - expected)
        max_error = float(np.max(errors))
        if max_error > atol:
            raise AssertionError(f"Q8_0 output projection differs at slot {SLOTS[i]}: {max_error}")
        results.append(
            {
                "visit_index": i,
                "state_slot": SLOTS[i],
                "node": visit.get("node"),
                "output_elements": int(actual.size),
                "maximum_absolute_error": max_error,
                "mean_absolute_error": float(np.mean(errors)),
                "projection_input_matches_gated_attention_bitwise": True,
            }
        )
    gguf.f.close()
    return {
        "task": "P1.215",
        "model_sha256": model_hash,
        "source_revision": SOURCE_REVISION,
        "weight": "blk.11.attn_output.weight",
        "weight_type": "Q8_0 (GGML type 8)",
        "weight_shape": [2304, 3072],
        "weight_payload_bytes": tensor["nbytes"],
        "weight_payload_sha256": weight_payload_sha256,
        "reference": "independently decoded Q8_0 weights, pinned Q8_0 input quantization, and F64 dense matrix multiply",
        "absolute_tolerance": atol,
        "visits": results,
        "all_three_projections_validated": True,
        "full_runtime_claim": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--atol", type=float, default=2e-5)
    args = parser.parse_args()
    _, visits = parse_capture(args.capture)
    result = validate(args.model, visits, args.atol)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS layer-11 Q8_0 output projection slots 11/29/41; worst max abs error "
        f"{max(row['maximum_absolute_error'] for row in result['visits']):.6g}"  # type: ignore[attr-defined]
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
