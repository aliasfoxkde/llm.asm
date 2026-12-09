#!/usr/bin/env python3
"""Verify selected layer-4 IQ2_XXS gate/up projections using project assembly."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from ggml_q8_k import dequantize_q8_k, quantize_q8_k
from gguf_iq2_xxs import decode_iq2_xxs
from verify_inkling_layer4_moe_ffn import parse_stage, read_capture

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
MAGIC = 0x32514949
INPUT_WIDTH = OUTPUT_WIDTH = 2304
EXPERT_COUNT = 128
TOP_K = TOKEN_COUNT = 8
BLOCK_BYTES = 66
Q8_BLOCK_BYTES = 292
ROW_BYTES = INPUT_WIDTH // 256 * BLOCK_BYTES
EXPERT_BYTES = OUTPUT_WIDTH * ROW_BYTES
PROJECT_UPSTREAM_TOLERANCE = 5e-4
F64_TOLERANCE = 5e-4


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


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_float_values(text: str) -> np.ndarray:
    return np.asarray(
        [float.fromhex(value) for value in text.split(",")], dtype=np.float32
    )


def load_weights(path: Path, expected_ids: set[int]) -> dict[int, bytes]:
    payloads: dict[int, bytes] = {}
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError("truncated IQ2_XXS expert weight export")
        magic, count = struct.unpack("<II", prefix)
        if magic != MAGIC or count != len(expected_ids):
            raise ValueError(
                "IQ2_XXS expert export header differs from route inventory"
            )
        for _ in range(count):
            header = stream.read(12)
            if len(header) != 12:
                raise ValueError("truncated IQ2_XXS expert record header")
            expert_id, size = struct.unpack("<iQ", header)
            payload = stream.read(size)
            if expert_id in payloads or size != EXPERT_BYTES or len(payload) != size:
                raise ValueError(
                    "duplicate, malformed or truncated IQ2_XXS expert slice"
                )
            payloads[expert_id] = payload
        if stream.read(1):
            raise ValueError("unexpected trailing IQ2_XXS expert export bytes")
    if set(payloads) != expected_ids:
        raise ValueError("exported IQ2_XXS expert IDs differ from captured routes")
    return payloads


def configure(path: Path):
    lib = ctypes.CDLL(str(path))
    f32p = ctypes.POINTER(ctypes.c_float)
    lib.inkling_iq2_xxs_quantize_q8_k.argtypes = [
        f32p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_uint64,
    ]
    lib.inkling_iq2_xxs_quantize_q8_k.restype = ctypes.c_int
    lib.inkling_iq2_xxs_project_range.argtypes = [
        ctypes.POINTER(TensorRange),
        ctypes.c_void_p,
        ctypes.c_uint64,
        f32p,
    ]
    lib.inkling_iq2_xxs_project_range.restype = ctypes.c_int
    lib.inkling_iq2_xxs_project_range_isa.argtypes = [
        ctypes.POINTER(TensorRange), ctypes.c_void_p, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float), ctypes.c_int,
    ]
    lib.inkling_iq2_xxs_project_range_isa.restype = ctypes.c_int
    lib.inkling_iq2_xxs_runtime_has_ssse3.restype = ctypes.c_int
    return lib


def verify(
    capture: Path,
    input_path: Path,
    weight_path: Path,
    router_capture: Path,
    runtime: Path,
    compare_isas: bool = False,
) -> dict:
    metadata, stages = read_capture(capture)
    if (
        metadata.get("format") != "inkling-layer4-moe-ffn-v1"
        or metadata.get("source_revision") != SOURCE_REVISION
    ):
        raise ValueError("layer-4 FFN capture provenance differs from pinned source")
    if (
        metadata.get("gate_up_weight_name") != "blk.4.ffn_gate_up_exps.weight"
        or metadata.get("gate_up_weight_type") != "iq2_xxs"
        or metadata.get("gate_up_weight_type_id") != "16"
        or metadata.get("gate_up_weight_shape") != "2304,2304,128,1"
        or metadata.get("gate_up_weight_bytes") != "175177728"
    ):
        raise ValueError(
            "active gate/up tensor identity or shape differs from contract"
        )
    ids = np.asarray(
        parse_stage("selected_experts", stages["selected_experts"]), dtype=np.int32
    )
    if (
        ids.shape != (TOKEN_COUNT * TOP_K,)
        or np.any(ids < 0)
        or np.any(ids >= EXPERT_COUNT)
    ):
        raise ValueError("captured expert IDs are invalid")
    upstream = np.asarray(
        parse_stage("gate_up", stages["gate_up"]), dtype=np.float32
    ).reshape(TOKEN_COUNT * TOP_K, OUTPUT_WIDTH)
    input_bytes = input_path.read_bytes()
    if len(input_bytes) != TOKEN_COUNT * INPUT_WIDTH * 4:
        raise ValueError("gate/up input export has an unexpected byte size")
    activations = (
        np.frombuffer(input_bytes, dtype="<f4")
        .astype(np.float32)
        .reshape(TOKEN_COUNT, INPUT_WIDTH)
    )
    router_metadata, router_stages = read_capture(router_capture)
    if (
        router_metadata.get("format") != "inkling-layer4-moe-router-v1"
        or router_metadata.get("source_revision") != SOURCE_REVISION
    ):
        raise ValueError("P1.432 router capture provenance differs")
    router_ids = np.asarray(
        parse_stage("selected_experts", router_stages["selected_experts"]),
        dtype=np.int32,
    )
    router_input = parse_float_values(
        router_stages["router_input"]["values_hex"]
    ).reshape(TOKEN_COUNT, INPUT_WIDTH)
    if (
        not np.array_equal(ids, router_ids)
        or activations.tobytes() != router_input.tobytes()
    ):
        raise ValueError(
            "gate/up input or IDs differ from the P1.432 normalized router boundary"
        )
    payloads = load_weights(weight_path, set(map(int, ids)))
    lib = configure(runtime)
    max_project_upstream = max_project_f64 = 0.0
    route_hashes: list[str] = []
    q8_hashes: list[str] = []
    for token in range(TOKEN_COUNT):
        activation = np.ascontiguousarray(activations[token], dtype=np.float32)
        q8_expected = quantize_q8_k(activation)
        q8_buffer = ctypes.create_string_buffer(len(q8_expected))
        if lib.inkling_iq2_xxs_quantize_q8_k(
            activation.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            INPUT_WIDTH,
            q8_buffer,
            len(q8_expected),
        ):
            raise RuntimeError(f"project Q8_K packing failed for token {token}")
        if q8_buffer.raw != q8_expected:
            raise AssertionError(
                f"project Q8_K packer differs from independent packer at token {token}"
            )
        q8_hashes.append(hashlib.sha256(q8_expected).hexdigest())
        q8_values = dequantize_q8_k(q8_expected, INPUT_WIDTH).astype(np.float64)
        for route in range(TOP_K):
            expert = int(ids[token * TOP_K + route])
            payload = payloads[expert]
            weights = ctypes.create_string_buffer(payload)
            view = TensorRange(
                16,
                2,
                (ctypes.c_uint64 * 2)(INPUT_WIDTH, OUTPUT_WIDTH),
                EXPERT_BYTES,
                0,
                OUTPUT_WIDTH,
                EXPERT_BYTES,
                ctypes.addressof(weights),
            )
            actual = np.empty(OUTPUT_WIDTH, dtype=np.float32)
            if lib.inkling_iq2_xxs_project_range(
                ctypes.byref(view),
                q8_buffer,
                INPUT_WIDTH // 256,
                actual.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ):
                raise RuntimeError(
                    f"project IQ2_XXS path failed at token {token}, route {route}"
                )
            if compare_isas:
                if not lib.inkling_iq2_xxs_runtime_has_ssse3():
                    raise RuntimeError("SSSE3 comparison requested on unsupported CPU")
                scalar = np.empty_like(actual)
                ssse3 = np.empty_like(actual)
                for isa, output in ((1, scalar), (2, ssse3)):
                    if lib.inkling_iq2_xxs_project_range_isa(
                        ctypes.byref(view), q8_buffer, INPUT_WIDTH // 256,
                        output.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), isa,
                    ):
                        raise RuntimeError(f"forced ISA projection failed for ISA {isa}")
                if not np.array_equal(scalar.view(np.uint32), ssse3.view(np.uint32)):
                    raise AssertionError(
                        f"scalar/SSSE3 mismatch at token {token}, route {route}"
                    )
            decoded = decode_iq2_xxs(payload, (OUTPUT_WIDTH, INPUT_WIDTH)).astype(
                np.float64
            )
            reference = (decoded @ q8_values).astype(np.float32)
            captured = upstream[token * TOP_K + route]
            max_project_upstream = max(
                max_project_upstream, float(np.max(np.abs(actual - captured)))
            )
            max_project_f64 = max(
                max_project_f64, float(np.max(np.abs(actual - reference)))
            )
            if np.max(np.abs(actual - captured)) > PROJECT_UPSTREAM_TOLERANCE:
                raise AssertionError(
                    f"project/upstream mismatch at token {token}, route {route}"
                )
            if np.max(np.abs(actual - reference)) > F64_TOLERANCE:
                raise AssertionError(
                    f"project/F64 mismatch at token {token}, route {route}"
                )
            route_hashes.append(hashlib.sha256(actual.tobytes()).hexdigest())
    return {
        "task": "P1.435",
        "result": "PASS selected IQ2_XXS expert gate/up projections",
        "model_sha256": MODEL_SHA256,
        "source_revision": SOURCE_REVISION,
        "capture_sha256": sha256(capture),
        "input_sha256": sha256(input_path),
        "weight_export_sha256": sha256(weight_path),
        "weight_export_bytes": weight_path.stat().st_size,
        "router_capture_sha256": sha256(router_capture),
        "runtime_library_sha256": sha256(runtime),
        "tensor": {
            "name": "blk.4.ffn_gate_up_exps.weight",
            "type": "IQ2_XXS",
            "shape": [2304, 2304, 128, 1],
            "expert_bytes": EXPERT_BYTES,
            "input_width": INPUT_WIDTH,
            "output_width": OUTPUT_WIDTH,
        },
        "routes_validated": TOKEN_COUNT * TOP_K,
        "unique_experts": len(payloads),
        "selected_expert_ids": list(map(int, ids)),
        "gate_up_input_matches_p1_432_router_input_bitwise": True,
        "project_q8_k_packer_matches_independent_reference": True,
        "project_assembly_vs_upstream_max_absolute_error": max_project_upstream,
        "project_assembly_vs_decoded_f64_max_absolute_error": max_project_f64,
        "project_upstream_tolerance": PROJECT_UPSTREAM_TOLERANCE,
        "f64_tolerance": F64_TOLERANCE,
        "q8_k_sha256": q8_hashes,
        "route_projection_sha256": route_hashes,
        "full_runtime_claim": False,
        "performance_claim": False,
        "scalar_ssse3_bitwise_parity_checked": compare_isas,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--activations", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--router-capture", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--compare-isas", action="store_true")
    parser.add_argument("--capture-source-sha256", required=True)
    parser.add_argument("--capture-binary-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(
        args.capture, args.activations, args.weights, args.router_capture, args.runtime,
        args.compare_isas,
    )
    result["capture_source_sha256"] = args.capture_source_sha256
    result["capture_binary_sha256"] = args.capture_binary_sha256
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"PASS P1.435; {result['routes_validated']} routes, {result['unique_experts']} IQ2_XXS experts"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
