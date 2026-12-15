#!/usr/bin/env python3
"""Validate bounded IQ4_NL expert projections for captured token positions."""

from __future__ import annotations

import argparse
import ctypes
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from ggml_q8_0 import quantize_q8_0
from inkling_tensor_views import VerifiedTensorPayloads
from test_q5_k_q8_k_matvec import MODEL_SHA256
from verify_inkling_iq4_nl_moe_trace import parse_trace
from verify_inkling_q5_k_full_projection import load_catalog

PINNED_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
SOURCE_CAPTURE_SHA256 = "e61706dead20702ad82ca8e860f7cc41436e8a7756b2252c1314394391b9d7a6"
FINAL_REFERENCE_SHA256 = "869eeae62e576de6b92f5b2f31dd13da4f771ec29113cd43865eb57a6ca5d22f"
TOLERANCE = 0.005

READ_CALLBACK = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_int32,
    ctypes.c_uint64,
    ctypes.c_uint64,
    ctypes.c_void_p,
    ctypes.c_uint64,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_capture(path: Path) -> tuple[dict[str, str], list[dict[str, str]]]:
    header: dict[str, str] = {}
    parsed: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    with gzip.open(path, "rt") as stream:
        if stream.readline().rstrip("\n") != "format\tinkling-iq4-nl-projection-routes-v1":
            raise ValueError("unsupported projection route trace format")
        for line in stream:
            key, sep, value = line.rstrip("\n").partition("\t")
            if not sep:
                raise ValueError("malformed projection route trace field")
            if key == "record_start":
                if current is not None or value != str(len(parsed)):
                    raise ValueError("nested or out-of-order projection route record")
                current = {}
                continue
            target = header if current is None else current
            if key in target:
                raise ValueError(f"duplicate projection route field {key}")
            target[key] = value
            if key == "projection_hex":
                parsed.append(current)  # type: ignore[arg-type]
                current = None
    if current is not None or len(parsed) != int(header.get("capture_count", -1)):
        raise ValueError("incomplete projection route trace")
    if set(header) != {
        "source_capture_sha256",
        "model_sha256",
        "pinned_llama_cpp_revision",
        "prompt",
        "prompt_token_count",
        "captured_token_indices",
        "capture_count",
    }:
        raise ValueError("projection route header differs from contract")
    return header, parsed


def values(text: str) -> np.ndarray:
    return np.asarray([float.fromhex(value) for value in text.split(",")], dtype=np.float32)


def configure_library(path: Path):
    lib = ctypes.CDLL(str(path))
    lib.inkling_iq4_nl_dispatch_project_ranges.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        READ_CALLBACK,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.inkling_iq4_nl_dispatch_project_ranges.restype = ctypes.c_int
    lib.inkling_iq4_nl_quantize_q8_0.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_uint64,
    ]
    lib.inkling_iq4_nl_quantize_q8_0.restype = ctypes.c_int
    lib.iq4_nl_quantize_q8_0_ref.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.iq4_nl_quantize_q8_0_ref.restype = ctypes.c_int
    lib.iq4_nl_q8_0_projection_oracle_rows.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.iq4_nl_q8_0_projection_oracle_rows.restype = ctypes.c_int
    return lib


def verify(
    trace_path: Path,
    final_trace_path: Path,
    model_path: Path,
    runtime_path: Path,
    chunk_rows: int = 1024,
) -> dict:
    header, records = parse_capture(trace_path)
    trace_hash = sha256(trace_path)
    if (
        header["source_capture_sha256"] != SOURCE_CAPTURE_SHA256
        or header["model_sha256"] != MODEL_SHA256
        or header["pinned_llama_cpp_revision"] != PINNED_REVISION
    ):
        raise ValueError("capture provenance differs from pinned source/model")
    final_hash = sha256(final_trace_path)
    if final_hash != FINAL_REFERENCE_SHA256:
        raise ValueError("P1.179 final-token reference digest mismatch")
    final_header, final_records = parse_trace(final_trace_path)
    if header["prompt"] != final_header["prompt"] or len(records) != 45:
        raise ValueError("capture prompt/graph coverage mismatch")
    token_indices = [int(v) for v in header["captured_token_indices"].split(",")]
    if (
        len(token_indices) < 2
        or token_indices != sorted(set(token_indices))
        or token_indices[0] < 0
        or token_indices[-1] != int(header["prompt_token_count"]) - 1
    ):
        raise ValueError("expected increasing token positions including the final prompt token")

    catalog = load_catalog()
    lib = configure_library(runtime_path)
    result_records = []
    active_total = inactive_total = 0
    total_range_bytes = max_range_bytes = range_reads = 0
    max_c_error = max_upstream_error = 0.0
    with VerifiedTensorPayloads(catalog, model_path) as source:
        if source.source_sha256 != MODEL_SHA256:
            raise ValueError("source GGUF full-file hash differs from pinned model")
        for order, record in enumerate(records):
            required = {
                "weight_name",
                "weight_ggml_type_id",
                "input_width",
                "output_width",
                "expert_count",
                "selection_count",
                "token_indices",
                "expert_ids",
                "activation_hex",
                "projection_hex",
            }
            if set(record) != required:
                raise ValueError("projection route record differs from schema")
            name = record["weight_name"]
            tensor = catalog.get(name)
            input_width, output_width, experts = tensor.shape
            selections = int(record["selection_count"])
            token_slots = len(record["token_indices"].split(","))
            if (
                tensor.rank != 3
                or tensor.ggml_type_id != 20
                or int(record["weight_ggml_type_id"]) != 20
                or (input_width, output_width, experts)
                != (
                    int(record["input_width"]),
                    int(record["output_width"]),
                    int(record["expert_count"]),
                )
                or selections != 8
                or token_slots != len(token_indices)
                or record["token_indices"] != ",".join(map(str, token_indices))
                or input_width % 32
            ):
                raise ValueError(f"tensor metadata mismatch for {name}")

            slots = selections * token_slots
            ids = np.asarray([int(v) for v in record["expert_ids"].split(",")], dtype=np.int32)
            activations = np.ascontiguousarray(
                values(record["activation_hex"]).reshape(slots, input_width)
            )
            upstream = np.ascontiguousarray(
                values(record["projection_hex"]).reshape(slots, output_width)
            )
            if (
                ids.size != slots
                or not np.isfinite(activations).all()
                or not np.isfinite(upstream).all()
            ):
                raise ValueError(f"captured route values invalid for {name}")
            if np.any(ids < -1) or np.any(ids >= experts):
                raise ValueError(f"expert ID out of range for {name}")
            final = final_records[order]
            if final["weight_name"] != name:
                raise ValueError("captured graph order differs from pinned final-token trace")
            final_ids = np.asarray([int(v) for v in final["expert_ids"].split(",")], dtype=np.int32)
            if (
                not np.array_equal(ids[-selections:], final_ids)
                or activations[-selections:].tobytes()
                != values(final["activation_hex"]).reshape(selections, input_width).tobytes()
                or upstream[-selections:].tobytes()
                != values(final["projection_hex"]).reshape(selections, output_width).tobytes()
            ):
                raise ValueError(f"final-token capture differs from pinned trace for {name}")

            row_blocks = input_width // 32
            row_bytes = row_blocks * 18
            expert_bytes = output_width * row_bytes
            expected_tensor_bytes = experts * expert_bytes
            if tensor.byte_size != expected_tensor_bytes:
                raise ValueError(f"tensor byte size does not match expert row layout for {name}")
            q8_bytes = row_blocks * 34
            active_slots = [i for i, expert in enumerate(ids) if expert >= 0]
            packed_by_slot: dict[int, bytes] = {}
            for slot in active_slots:
                activation = np.ascontiguousarray(activations[slot], dtype=np.float32)
                ref_buffer = (ctypes.c_uint8 * q8_bytes)()
                activation_ptr = activation.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                if lib.iq4_nl_quantize_q8_0_ref(activation_ptr, row_blocks, ref_buffer):
                    raise ValueError(f"C Q8_0 oracle failed for {name} route {slot}")
                c_packed = bytes(ref_buffer)
                py_packed = quantize_q8_0(activation)
                if py_packed != c_packed:
                    raise ValueError(
                        f"Python Q8_0 activation bytes differ from C oracle for {name}"
                    )
                packed_by_slot[slot] = c_packed

            expected = np.zeros_like(upstream)
            callback_error: list[str] = []

            def read_rows(
                _ctx,
                expert_id,
                first_row,
                row_count,
                destination,
                capacity,
                callback_error=callback_error,
                name=name,
                row_bytes=row_bytes,
                expert_bytes=expert_bytes,
                active_slots=active_slots,
                ids=ids,
                q8_bytes=q8_bytes,
                packed_by_slot=packed_by_slot,
                row_blocks=row_blocks,
                expected=expected,
            ):
                nonlocal total_range_bytes, max_range_bytes, range_reads
                try:
                    expected_bytes = row_count * row_bytes
                    if capacity != expected_bytes or row_count > chunk_rows:
                        raise ValueError("range callback exceeded the declared row bound")
                    relative = expert_id * expert_bytes + first_row * row_bytes
                    payload = source.read_range(name, relative, expected_bytes)
                    ctypes.memmove(destination, payload, len(payload))
                    payload_buf = (ctypes.c_uint8 * len(payload)).from_buffer_copy(payload)
                    for slot in active_slots:
                        if ids[slot] != expert_id:
                            continue
                        packed = (ctypes.c_uint8 * q8_bytes).from_buffer_copy(packed_by_slot[slot])
                        oracle_out = (ctypes.c_float * row_count)()
                        if lib.iq4_nl_q8_0_projection_oracle_rows(
                            payload_buf, row_count, packed, row_blocks, oracle_out
                        ):
                            raise ValueError("C row projection oracle failed")
                        expected[slot, first_row : first_row + row_count] = np.ctypeslib.as_array(
                            oracle_out
                        )
                    total_range_bytes += len(payload)
                    max_range_bytes = max(max_range_bytes, len(payload))
                    range_reads += 1
                    return 0
                except Exception as exc:  # propagate Python errors across the C callback boundary
                    callback_error.append(str(exc))
                    return 1

            callback = READ_CALLBACK(read_rows)
            route_ids = (ctypes.c_int32 * slots)(*ids.tolist())
            actual = np.zeros_like(upstream)
            active_count = ctypes.c_uint64()
            inactive_count = ctypes.c_uint64()
            status = lib.inkling_iq4_nl_dispatch_project_ranges(
                route_ids,
                experts,
                selections,
                token_slots,
                input_width,
                output_width,
                tensor.byte_size,
                chunk_rows,
                callback,
                None,
                activations.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                actual.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(active_count),
                ctypes.byref(inactive_count),
            )
            if callback_error:
                raise ValueError(callback_error[0])
            if status:
                raise ValueError(f"bounded indexed projection failed for {name}: status {status}")
            inactive = ids == -1
            if np.any(upstream[inactive] != 0) or np.any(actual[inactive] != 0):
                raise ValueError(f"inactive route output is nonzero for {name}")
            c_error = np.abs(actual - expected)
            upstream_error = np.abs(actual - upstream)
            if np.any(c_error > 1e-6):
                raise ValueError(f"assembly/C oracle mismatch for {name}")
            if np.any(upstream_error > TOLERANCE):
                raise ValueError(
                    f"upstream projection mismatch for {name}: {float(upstream_error.max())}"
                )
            active_total += active_count.value
            inactive_total += inactive_count.value
            max_c_error = max(max_c_error, float(c_error.max()))
            max_upstream_error = max(max_upstream_error, float(upstream_error.max()))
            result_records.append(
                {
                    "graph_order": order,
                    "tensor": name,
                    "active_routes": active_count.value,
                    "inactive_routes": inactive_count.value,
                    "assembly_c_max_abs_error": float(c_error.max()),
                    "upstream_max_abs_error": float(upstream_error.max()),
                }
            )
            if order % 5 == 4:
                print(
                    f"validated {order + 1}/{len(records)} nodes; {active_total} active routes; "
                    f"{total_range_bytes} source bytes read",
                    flush=True,
                )

    if len(result_records) != 45 or not active_total:
        raise ValueError("captured graph/route coverage differs from expected fixed prompt")
    return {
        "pinned_llama_cpp_revision": PINNED_REVISION,
        "model_sha256": MODEL_SHA256,
        "trace_sha256": trace_hash,
        "source_capture_sha256": header["source_capture_sha256"],
        "final_reference_sha256": final_hash,
        "prompt": header["prompt"],
        "prompt_token_count": int(header["prompt_token_count"]),
        "captured_token_indices": token_indices,
        "iq4_nl_nodes": len(result_records),
        "iq4_nl_tensors": len({r["tensor"] for r in result_records}),
        "active_routes": active_total,
        "inactive_routes": inactive_total,
        "assembly_c_max_absolute_error": max_c_error,
        "upstream_max_absolute_error": max_upstream_error,
        "upstream_tolerance": TOLERANCE,
        "range_read_count": range_reads,
        "total_range_payload_bytes": total_range_bytes,
        "max_range_payload_bytes": max_range_bytes,
        "max_rows_per_range": chunk_rows,
        "bounded_source_reads": True,
        "performance_claim": False,
        "records": result_records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--final-token-reference", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--chunk-rows", type=int, default=1024)
    args = parser.parse_args()
    result = verify(
        args.trace, args.final_token_reference, args.model, args.runtime, args.chunk_rows
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS bounded multi-token IQ4_NL projections: {result['active_routes']} routes; "
        f"assembly/C max {result['assembly_c_max_absolute_error']:.7g}; "
        f"upstream max {result['upstream_max_absolute_error']:.7g}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
