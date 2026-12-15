#!/usr/bin/env python3
"""Run project BF16 CPU projection paths on captured layer-4 R and sink weights."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
from pathlib import Path
from typing import cast

from verify_inkling_layer4_relative_logits import (
    capture_content_sha256,
    read_capture,
)

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
INPUT_WIDTH = 2304
PROJECTIONS: dict[str, dict[str, object]] = {
    "r": {"rows": 384, "shape": (2304, 384, 1, 1)},
    "sink": {"rows": 24, "shape": (2304, 24, 1, 1)},
}
TOLERANCE = 2e-4


class TensorRange(ctypes.Structure):
    _fields_ = [
        ("ggml_type_id", ctypes.c_uint32),
        ("rank", ctypes.c_uint32),
        ("dimensions", ctypes.c_uint64 * 2),
        ("tensor_byte_size", ctypes.c_uint64),
        ("first_row", ctypes.c_uint64),
        ("row_count", ctypes.c_uint64),
        ("payload_byte_size", ctypes.c_uint64),
        ("row_payload", ctypes.POINTER(ctypes.c_uint16)),
    ]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--capture-validation", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.model_sha256 != MODEL_SHA256:
        raise ValueError("model SHA-256 differs from the pinned Inkling fixture")
    capture_validation = json.loads(args.capture_validation.read_text(encoding="utf-8"))
    capture_sha256 = capture_content_sha256(args.capture)
    if (
        capture_validation.get("task") != "P1.424"
        or capture_validation.get("model_sha256") != args.model_sha256
        or capture_validation.get("capture_sha256") != capture_sha256
    ):
        raise ValueError("capture differs from the validated P1.424 trace")

    metadata, fields = read_capture(args.capture)
    if metadata.get("format") != "inkling-layer4-relative-logits-v1":
        raise ValueError("capture format differs from the layer-4 fixture")
    stages: dict[str, list[float]] = {}
    for kind, descriptor in PROJECTIONS.items():
        weight_shape = tuple(int(value) for value in metadata[f"{kind}_weight_shape"].split(","))
        if (
            metadata.get(f"{kind}_weight_type") != "bf16"
            or metadata.get(f"{kind}_weight_type_id") != "30"
            or weight_shape != descriptor["shape"]
        ):
            raise ValueError(f"{kind} weight type or dimensions differ")
        if metadata.get(f"{kind}_weight_payload_file") != f"{kind}.bin":
            raise ValueError(f"{kind} payload filename differs")
        rows = descriptor["rows"]
        for role, shape in (("input", (INPUT_WIDTH, 8, 1, 1)), ("output", (rows, 8, 1, 1))):
            name = f"layer4_{kind}_projection_{role}"
            stage = fields[name]
            actual_shape = tuple(int(value) for value in stage["shape"].split(","))
            values = [float.fromhex(value) for value in stage["values_hex"].split(",")]
            if (
                stage.get("type") != "f32"
                or actual_shape != shape
                or len(values) != math.prod(shape)  # type: ignore[arg-type]
                or not all(map(math.isfinite, values))
            ):
                raise ValueError(f"{name} tensor shape, type, or values differ")
            stages[name] = values

    runtime = ctypes.CDLL(str(args.runtime))
    batch = runtime.inkling_bf16_project_batch
    batch.argtypes = [
        ctypes.POINTER(TensorRange),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
    ]
    batch.restype = ctypes.c_int
    batch_sse2 = runtime.inkling_bf16_project_batch_sse2
    batch_sse2.argtypes = batch.argtypes
    batch_sse2.restype = ctypes.c_int
    scalar = runtime.inkling_bf16_project_range_scalar
    scalar.argtypes = [
        ctypes.POINTER(TensorRange),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
    ]
    scalar.restype = ctypes.c_int
    avx2_available = runtime.inkling_bf16_project_batch8_avx2_nasm_available
    avx2_available.argtypes = []
    avx2_available.restype = ctypes.c_int

    results = {}
    for kind, descriptor in PROJECTIONS.items():
        rows = int(cast("int", descriptor["rows"]))
        payload = (args.weights / f"{kind}.bin").read_bytes()
        expected_bytes = INPUT_WIDTH * rows * 2
        if len(payload) != expected_bytes or len(payload) != int(metadata[f"{kind}_weight_bytes"]):
            raise ValueError(f"{kind} payload byte count differs from tensor metadata")
        payload_words = (ctypes.c_uint16 * (len(payload) // 2)).from_buffer_copy(payload)
        view = TensorRange(
            30,
            2,
            (ctypes.c_uint64 * 2)(INPUT_WIDTH, rows),
            len(payload),
            0,
            rows,
            len(payload),
            ctypes.cast(payload_words, ctypes.POINTER(ctypes.c_uint16)),
        )
        activations = (ctypes.c_float * (INPUT_WIDTH * 8))(
            *stages[f"layer4_{kind}_projection_input"]
        )
        captured = stages[f"layer4_{kind}_projection_output"]
        dispatched = (ctypes.c_float * (rows * 8))()
        explicit = (ctypes.c_float * (rows * 8))()
        scalar_max_error = 0.0
        for token in range(8):
            one_output = (ctypes.c_float * rows)()
            activation_offset = token * INPUT_WIDTH
            if (
                scalar(
                    ctypes.byref(view),
                    ctypes.cast(
                        ctypes.byref(
                            activations, activation_offset * ctypes.sizeof(ctypes.c_float)
                        ),
                        ctypes.POINTER(ctypes.c_float),
                    ),
                    INPUT_WIDTH,
                    one_output,
                )
                != 0
            ):
                raise ValueError(f"{kind} scalar reference rejected token {token}")
            for row in range(rows):
                scalar_max_error = max(
                    scalar_max_error,
                    abs(float(one_output[row]) - captured[token * rows + row]),
                )
        if batch(ctypes.byref(view), activations, INPUT_WIDTH, 8, dispatched) != 0:
            raise ValueError(f"{kind} generic-dispatch projection failed")
        if batch_sse2(ctypes.byref(view), activations, INPUT_WIDTH, 8, explicit) != 0:
            raise ValueError(f"{kind} SSE2 batch projection failed")
        dispatch_error = max(
            abs(float(dispatched[index]) - captured[index]) for index in range(rows * 8)
        )
        sse2_error = max(abs(float(explicit[index]) - captured[index]) for index in range(rows * 8))
        dispatch_sse2_error = max(
            abs(float(dispatched[index]) - float(explicit[index])) for index in range(rows * 8)
        )
        if not all(map(math.isfinite, (dispatch_error, sse2_error, scalar_max_error))):
            raise ValueError(f"{kind} produced a non-finite error")
        if max(dispatch_error, sse2_error, scalar_max_error) > TOLERANCE:
            raise ValueError(f"{kind} project BF16 result exceeds {TOLERANCE}")
        results[kind] = {
            "weight_sha256": sha256(payload),
            "payload_bytes": len(payload),
            "output_values_checked": rows * 8,
            "generic_dispatch_max_absolute_error": dispatch_error,
            "explicit_sse2_max_absolute_error": sse2_error,
            "scalar_reference_max_absolute_error": scalar_max_error,
            "generic_vs_sse2_max_absolute_error": dispatch_sse2_error,
            "tolerance": TOLERANCE,
        }

    result = {
        "task": "P1.425",
        "result": "PASS project BF16 layer-4 R and sink projections",
        "model_sha256": args.model_sha256,
        "capture_sha256": capture_sha256,
        "capture_validation_sha256": sha256(args.capture_validation.read_bytes()),
        "capture_source_sha256": capture_validation["capture_source_sha256"],
        "capture_binary_sha256": capture_validation["capture_binary_sha256"],
        "avx2_nasm_available": bool(avx2_available()),
        "runtime_library_sha256": sha256(args.runtime.read_bytes()),
        "projections": results,
        "full_runtime_claim": False,
        "gpu_claim": False,
        "performance_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("PASS P1.425; project BF16 R/sink projections match the captured CPU graph")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
