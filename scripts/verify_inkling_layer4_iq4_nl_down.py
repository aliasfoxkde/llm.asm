#!/usr/bin/env python3
"""Verify captured layer-4 IQ4_NL expert down projections with project assembly."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from verify_inkling_layer4_moe_ffn import parse_stage, read_capture

MAGIC = 0x314E4C49
MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
INPUT_WIDTH = 1152
OUTPUT_WIDTH = 2304
EXPERT_BYTES = 1_492_992
ROUTE_COUNT = 64
UPSTREAM_TOLERANCE = 1e-3


class TensorRange(ctypes.Structure):
    _fields_ = [
        ("ggml_type_id", ctypes.c_uint32),
        ("rank", ctypes.c_uint32),
        ("dimensions", ctypes.c_uint64 * 2),
        ("tensor_byte_size", ctypes.c_uint64),
        ("first_row", ctypes.c_uint64),
        ("row_count", ctypes.c_uint64),
        ("payload_byte_size", ctypes.c_uint64),
        ("row_payload", ctypes.c_void_p),
    ]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_weights(path: Path, expected_ids: set[int]) -> dict[int, bytes]:
    payloads: dict[int, bytes] = {}
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError("truncated IQ4_NL expert weight export")
        magic, count = struct.unpack("<II", prefix)
        if magic != MAGIC or count != len(expected_ids):
            raise ValueError("IQ4_NL expert export header differs from route inventory")
        for _ in range(count):
            header = stream.read(12)
            if len(header) != 12:
                raise ValueError("truncated IQ4_NL expert record")
            expert_id, size = struct.unpack("<iQ", header)
            payload = stream.read(size)
            if expert_id in payloads or size != EXPERT_BYTES or len(payload) != size:
                raise ValueError(
                    "duplicate, malformed or truncated IQ4_NL expert payload"
                )
            payloads[expert_id] = payload
        if stream.read(1):
            raise ValueError("unexpected trailing IQ4_NL expert export bytes")
    if set(payloads) != expected_ids:
        raise ValueError("exported IQ4_NL expert IDs differ from captured routes")
    return payloads


def configure(path: Path):
    lib = ctypes.CDLL(str(path))
    f32p = ctypes.POINTER(ctypes.c_float)
    lib.inkling_iq4_nl_quantize_q8_0.argtypes = [
        f32p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_uint64,
    ]
    lib.inkling_iq4_nl_quantize_q8_0.restype = ctypes.c_int
    lib.iq4_nl_quantize_q8_0_ref.argtypes = [
        f32p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.iq4_nl_quantize_q8_0_ref.restype = ctypes.c_int
    lib.inkling_iq4_nl_project_range.argtypes = [
        ctypes.POINTER(TensorRange),
        ctypes.c_void_p,
        ctypes.c_uint64,
        f32p,
    ]
    lib.inkling_iq4_nl_project_range.restype = ctypes.c_int
    lib.iq4_nl_q8_0_projection_oracle_rows.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_uint64,
        f32p,
    ]
    lib.iq4_nl_q8_0_projection_oracle_rows.restype = ctypes.c_int
    return lib


def run(capture: Path, weights_path: Path, library_path: Path) -> dict:
    metadata, fields = read_capture(capture)
    if metadata.get("format") != "inkling-layer4-moe-ffn-v1":
        raise ValueError("unsupported layer-4 FFN capture")
    if (
        metadata.get("down_weight_type") != "iq4_nl"
        or metadata.get("down_weight_type_id") != "20"
    ):
        raise ValueError("active down tensor is not IQ4_NL")
    if (
        metadata.get("down_weight_shape") != "1152,2304,128,1"
        or metadata.get("down_weight_bytes") != "191102976"
    ):
        raise ValueError("active down tensor shape/size differs from pinned contract")
    ids = np.asarray(
        parse_stage("selected_experts", fields["selected_experts"]), dtype=np.int32
    )
    activations = np.asarray(
        parse_stage("situ", fields["situ"]), dtype=np.float32
    ).reshape(ROUTE_COUNT, INPUT_WIDTH)
    upstream = np.asarray(
        parse_stage("down", fields["down"]), dtype=np.float32
    ).reshape(ROUTE_COUNT, OUTPUT_WIDTH)
    if (
        ids.size != ROUTE_COUNT
        or not np.isfinite(activations).all()
        or not np.isfinite(upstream).all()
    ):
        raise ValueError("route capture contains invalid IDs or non-finite values")
    payloads = load_weights(weights_path, set(map(int, ids)))
    lib = configure(library_path)
    project_error = oracle_error = upstream_error = 0.0
    projection_hashes = []
    for route, expert in enumerate(ids):
        payload = payloads[int(expert)]
        weight_buffer = ctypes.create_string_buffer(payload)
        activation = np.ascontiguousarray(activations[route], dtype=np.float32)
        q8_size = INPUT_WIDTH // 32 * 34
        q8 = ctypes.create_string_buffer(q8_size)
        q8_ref = (ctypes.c_uint8 * q8_size)()
        if lib.inkling_iq4_nl_quantize_q8_0(
            activation.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            INPUT_WIDTH,
            q8,
            q8_size,
        ) or lib.iq4_nl_quantize_q8_0_ref(
            activation.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            INPUT_WIDTH // 32,
            q8_ref,
        ):
            raise RuntimeError("Q8_0 activation pack failed")
        if q8.raw != bytes(q8_ref):
            raise AssertionError(
                "project Q8_0 packer differs from independent reference"
            )
        view = TensorRange(
            20,
            2,
            (ctypes.c_uint64 * 2)(INPUT_WIDTH, OUTPUT_WIDTH),
            EXPERT_BYTES,
            0,
            OUTPUT_WIDTH,
            EXPERT_BYTES,
            ctypes.addressof(weight_buffer),
        )
        actual = np.empty(OUTPUT_WIDTH, dtype=np.float32)
        oracle = np.empty(OUTPUT_WIDTH, dtype=np.float32)
        if lib.inkling_iq4_nl_project_range(
            ctypes.byref(view),
            q8,
            INPUT_WIDTH // 32,
            actual.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ):
            raise RuntimeError(f"project IQ4_NL assembly failed for route {route}")
        if lib.iq4_nl_q8_0_projection_oracle_rows(
            weight_buffer,
            OUTPUT_WIDTH,
            q8,
            INPUT_WIDTH // 32,
            oracle.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ):
            raise RuntimeError(f"independent IQ4_NL oracle failed for route {route}")
        project_error = max(project_error, float(np.max(np.abs(actual - oracle))))
        oracle_error = max(
            oracle_error, float(np.max(np.abs(oracle - upstream[route])))
        )
        upstream_error = max(
            upstream_error, float(np.max(np.abs(actual - upstream[route])))
        )
        projection_hashes.append(hashlib.sha256(actual.tobytes()).hexdigest())
    if project_error > 1e-6:
        raise AssertionError(
            f"project assembly/reference error {project_error} exceeds 1e-6"
        )
    if upstream_error > UPSTREAM_TOLERANCE:
        raise AssertionError(
            f"project/upstream error {upstream_error} exceeds {UPSTREAM_TOLERANCE}"
        )
    return {
        "task": "P1.434",
        "result": "PASS selected IQ4_NL expert down projections",
        "model_sha256": MODEL_SHA256,
        "source_revision": SOURCE_REVISION,
        "capture_sha256": digest(capture),
        "weight_export_sha256": digest(weights_path),
        "weight_export_bytes": weights_path.stat().st_size,
        "runtime_library_sha256": digest(library_path),
        "tensor": {
            "name": "blk.4.ffn_down_exps.weight",
            "type": "IQ4_NL",
            "shape": [1152, 2304, 128, 1],
            "expert_bytes": EXPERT_BYTES,
        },
        "routes_validated": ROUTE_COUNT,
        "unique_experts": len(payloads),
        "selected_expert_ids": list(map(int, ids)),
        "activation_format": "Q8_0",
        "project_packer_matches_independent_reference": True,
        "project_assembly_vs_independent_oracle_max_absolute_error": project_error,
        "independent_oracle_vs_upstream_max_absolute_error": oracle_error,
        "project_assembly_vs_upstream_max_absolute_error": upstream_error,
        "upstream_tolerance": UPSTREAM_TOLERANCE,
        "route_projection_sha256": projection_hashes,
        "full_runtime_claim": False,
        "performance_claim": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--capture-source-sha256", required=True)
    parser.add_argument("--capture-binary-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.capture, args.weights, args.runtime)
    result["capture_source_sha256"] = args.capture_source_sha256
    result["capture_binary_sha256"] = args.capture_binary_sha256
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"PASS P1.434; {result['routes_validated']} routes, {result['unique_experts']} unique IQ4_NL experts"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
