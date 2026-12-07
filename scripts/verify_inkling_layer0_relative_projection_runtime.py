#!/usr/bin/env python3
"""Validate baseline assembly BF16 projection against C and the pinned fixture."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
CAPTURE_SHA256 = "421456993055106ce4f9f0053be466152d87119c13911e9c87509fae18600713"
WEIGHT_SHA256 = "045ca8a488127a282aaec4b1d92213a8d3e2b2f9a9699896c39dfb453fc4622e"
CLIP_SHA256 = "cb6821d41d271b25d517209e12934c8291f1435555bc00c35681ecc231ab7ce9"
PROJECTION_TOLERANCE = 2e-4
CLIP_TOLERANCE = 5e-5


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


def float_values(record: dict[str, str]) -> np.ndarray:
    return np.fromiter((float.fromhex(value) for value in record["values_hex"].split(",")),
                       dtype=np.float32)


def check_invalid_contract(api, descriptor: TensorRange, activation, output) -> None:
    pointer = ctypes.POINTER(ctypes.c_float)
    if api(None, activation.ctypes.data_as(pointer), 2304, output.ctypes.data_as(pointer)) != 1:
        raise AssertionError("null BF16 tensor view was accepted")
    if api(ctypes.byref(descriptor), activation.ctypes.data_as(pointer), 2303,
           output.ctypes.data_as(pointer)) != 1:
        raise AssertionError("activation width mismatch was accepted")
    invalid = TensorRange.from_buffer_copy(descriptor)
    invalid.ggml_type_id = 0
    if api(ctypes.byref(invalid), activation.ctypes.data_as(pointer), 2304,
           output.ctypes.data_as(pointer)) != 1:
        raise AssertionError("wrong tensor type was accepted")
    invalid = TensorRange.from_buffer_copy(descriptor)
    invalid.payload_byte_size -= 1
    if api(ctypes.byref(invalid), activation.ctypes.data_as(pointer), 2304,
           output.ctypes.data_as(pointer)) != 1:
        raise AssertionError("short tensor range was accepted")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--weight-payload", type=Path, required=True)
    parser.add_argument("--clip-payload", type=Path, required=True)
    parser.add_argument("--payload-manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    weight = args.weight_payload.read_bytes()
    clip_payload = args.clip_payload.read_bytes()
    manifest = json.loads(args.payload_manifest.read_text())
    if manifest.get("model_sha256") != MODEL_SHA256:
        raise ValueError("payload manifest differs from the pinned model")
    for name, payload, expected in (
        ("blk.0.attn_rel.weight", weight, WEIGHT_SHA256),
        ("blk.0.attn_rel_clip.weight", clip_payload, CLIP_SHA256),
    ):
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"pinned tensor bytes differ for {name}")
    if len(weight) != 2304 * 384 * 2 or len(clip_payload) != 16 * 24 * 4:
        raise ValueError("pinned BF16 weight or clip scale size differs")
    if hashlib.sha256(args.capture.read_bytes()).hexdigest() != CAPTURE_SHA256:
        raise ValueError("P1.341 capture hash differs")

    from verify_inkling_layer0_relative_projection_capture import parse as parse_capture
    _, records = parse_capture(args.capture)
    activations = float_values(records["relative_projection_input"]).reshape(8, 2304)
    upstream = float_values(records["relative_projection_output"]).reshape(8, 384)
    callback = float_values(records["rcur_output"]).reshape(8, 24, 16)

    matrix_storage = (ctypes.c_uint16 * (2304 * 384)).from_buffer_copy(weight)
    matrix_pointer = ctypes.cast(matrix_storage, ctypes.POINTER(ctypes.c_uint16))
    library = ctypes.CDLL(str(args.runtime))
    api = library.inkling_bf16_project_range
    api.argtypes = [ctypes.POINTER(TensorRange), ctypes.POINTER(ctypes.c_float), ctypes.c_uint64,
                    ctypes.POINTER(ctypes.c_float)]
    api.restype = ctypes.c_int
    oracle = library.bf16_f32_project_range_oracle
    oracle.argtypes = [ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_float),
                       ctypes.c_uint64, ctypes.c_uint64, ctypes.POINTER(ctypes.c_float)]
    oracle.restype = ctypes.c_int

    row_bytes = 2304 * 2
    descriptor = TensorRange(30, 2, (ctypes.c_uint64 * 2)(2304, 384), len(weight),
                             0, 384, len(weight), matrix_pointer)
    assembly_rows: list[np.ndarray] = []
    oracle_rows: list[np.ndarray] = []
    for token in range(8):
        activation = np.ascontiguousarray(activations[token], dtype=np.float32)
        activation_pointer = activation.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        assembly = np.full(384, np.nan, dtype=np.float32)
        reference = np.full(384, np.nan, dtype=np.float32)
        if api(ctypes.byref(descriptor), activation_pointer, 2304,
               assembly.ctypes.data_as(ctypes.POINTER(ctypes.c_float))) != 0:
            raise AssertionError(f"assembly BF16 projection rejected token {token}")
        if oracle(matrix_pointer, activation_pointer, 2304, 384,
                  reference.ctypes.data_as(ctypes.POINTER(ctypes.c_float))) != 0:
            raise AssertionError(f"C BF16 oracle rejected token {token}")
        if not np.isfinite(assembly).all() or not np.isfinite(reference).all():
            raise AssertionError(f"BF16 projection produced non-finite output for token {token}")
        if not np.array_equal(assembly, reference):
            raise AssertionError(f"assembly and C BF16 projection differ at token {token}")
        if np.any(np.abs(assembly - upstream[token]) > PROJECTION_TOLERANCE):
            raise AssertionError(f"assembly projection differs from upstream at token {token}")
        assembly_rows.append(assembly)
        oracle_rows.append(reference)

    scales = np.frombuffer(clip_payload, dtype="<f4").reshape(24, 16)
    source_clip = callback.reshape(8, 24, 16)
    clipped = []
    for rows in assembly_rows:
        scaled = np.asarray(rows.reshape(24, 16) * scales, dtype=np.float32)
        norms = np.sqrt(np.sum(scaled.astype(np.float64) ** 2, axis=1, dtype=np.float64)).astype(np.float32)
        denoms = np.maximum(norms, np.float32(8.0))
        reciprocal = np.asarray(np.float32(1.0) / denoms, dtype=np.float32)
        normalized = np.asarray(scaled * reciprocal[:, None], dtype=np.float32)
        clipped.append(np.asarray(normalized * np.float32(8.0), dtype=np.float32))
    clipped_array = np.stack(clipped)
    clip_error = np.abs(clipped_array - source_clip)
    if np.any(clip_error > CLIP_TOLERANCE):
        raise AssertionError(f"assembly output clipping differs from capture: {float(clip_error.max())}")

    check_invalid_contract(api, descriptor, np.ascontiguousarray(activations[0]),
                           np.empty(384, dtype=np.float32))
    row_start, row_count = 19, 7
    ranged = TensorRange(30, 2, (ctypes.c_uint64 * 2)(2304, 384), len(weight),
                         row_start, row_count, row_count * row_bytes,
                         ctypes.cast(ctypes.byref(matrix_storage, row_start * row_bytes),
                                     ctypes.POINTER(ctypes.c_uint16)))
    range_output = np.full(10, np.float32(123.0), dtype=np.float32)
    range_pointer = range_output.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    activation = np.ascontiguousarray(activations[-1], dtype=np.float32)
    if api(ctypes.byref(ranged), activation.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 2304,
           range_pointer) != 0:
        raise AssertionError("valid bounded BF16 row range was rejected")
    if not np.array_equal(range_output[:row_count], assembly_rows[-1][row_start:row_start + row_count]) or \
            not np.all(range_output[row_count:] == np.float32(123.0)):
        raise AssertionError("bounded BF16 row-range output or guard values differ")

    result = {
        "task": "P1.343", "model_sha256": MODEL_SHA256,
        "weight_payload_sha256": hashlib.sha256(weight).hexdigest(),
        "capture_sha256": CAPTURE_SHA256,
        "projection_values": 8 * 384,
        "assembly_c_mismatches": 0,
        "assembly_upstream_max_absolute_error": float(np.max(np.abs(np.stack(assembly_rows) - upstream))),
        "projection_tolerance": PROJECTION_TOLERANCE,
        "clipped_values": 8 * 24 * 16,
        "clipping_max_absolute_error": float(clip_error.max()),
        "clip_tolerance": CLIP_TOLERANCE,
        "bounded_row_range_and_guard_passed": True,
        "invalid_contract_cases_passed": True,
        "full_runtime_or_performance_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"PASS P1.343 BF16 assembly: {result['projection_values']} values, exact C parity, "
          f"upstream max error {result['assembly_upstream_max_absolute_error']:.7g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
