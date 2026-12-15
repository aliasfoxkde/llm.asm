#!/usr/bin/env python3
"""Validate multi-token upstream IQ4_NL route grouping and output scatter."""

from __future__ import annotations

import argparse
import ctypes
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from test_q5_k_q8_k_matvec import MODEL_SHA256, load_catalog
from verify_inkling_iq4_nl_moe_trace import IQ4_NL_TYPE, expected_occurrences, parse_trace

FINAL_REFERENCE_SHA256 = "869eeae62e576de6b92f5b2f31dd13da4f771ec29113cd43865eb57a6ca5d22f"
SOURCE_CAPTURE_SHA256 = "e61706dead20702ad82ca8e860f7cc41436e8a7756b2252c1314394391b9d7a6"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Route(ctypes.Structure):
    _fields_ = [
        ("expert_id", ctypes.c_int32),
        ("token_index", ctypes.c_uint64),
        ("selection_index", ctypes.c_uint64),
        ("output_slot", ctypes.c_uint64),
        ("output_element_offset", ctypes.c_uint64),
    ]


def records(path: Path):
    header: dict[str, str] = {}
    result: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        if stream.readline().rstrip("\n") != "format\tinkling-iq4-nl-dispatch-traces-v1":
            raise ValueError("unsupported bounded multi-token trace format")
        for line in stream:
            key, sep, value = line.rstrip("\n").partition("\t")
            if not sep:
                raise ValueError("malformed multi-token trace field")
            if key == "record_start":
                if current is not None or value != str(len(result)):
                    raise ValueError("nested or out-of-order multi-token record")
                current = {}
                continue
            target = header if current is None else current
            if key in target:
                raise ValueError(f"duplicate multi-token trace field {key}")
            target[key] = value
            if key == "projection_hex":
                result.append(current)  # type: ignore[arg-type]
                current = None
    if current is not None:
        raise ValueError("unterminated multi-token record")
    if int(header.get("capture_count", -1)) != len(result):
        raise ValueError("multi-token capture count mismatch")
    if set(header) != {
        "source_capture_sha256",
        "model_sha256",
        "pinned_llama_cpp_revision",
        "prompt",
        "prompt_token_count",
        "captured_token_indices",
        "capture_count",
    }:
        raise ValueError("multi-token header fields differ from contract")
    return header, result


def f32_values(text: str) -> np.ndarray:
    return np.asarray([float.fromhex(value) for value in text.split(",")], dtype="<f4")


def configure_library(path: Path):
    lib = ctypes.CDLL(str(path))
    lib.inkling_moe_build_dispatch.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(Route),
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.inkling_moe_build_dispatch.restype = ctypes.c_int
    lib.inkling_moe_scatter_outputs.argtypes = [
        ctypes.POINTER(Route),
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.inkling_moe_scatter_outputs.restype = ctypes.c_int
    return lib


def verify(trace: Path, final_trace: Path, dispatch_lib: Path) -> dict:
    trace_hash = file_sha256(trace)
    final_hash = file_sha256(final_trace)
    if final_hash != FINAL_REFERENCE_SHA256:
        raise ValueError("pinned final-token reference digest differs from P1.179 evidence")
    header, captured_records = records(trace)
    if (
        header["source_capture_sha256"] != SOURCE_CAPTURE_SHA256
        or header["model_sha256"] != MODEL_SHA256
    ):
        raise ValueError("bounded capture source/model digest differs from pinned evidence")
    if header["pinned_llama_cpp_revision"] != "171527522610996f5f0acf12334e185156ca8f44":
        raise ValueError("bounded capture llama.cpp revision mismatch")
    final_header, final_records = parse_trace(final_trace)
    if final_header["prompt"] != "What is 1 + 1?":
        raise ValueError("final-token reference prompt mismatch")
    catalog = load_catalog()
    lib = configure_library(dispatch_lib)
    names: Counter[str] = Counter()
    active_total = inactive_total = compared_values = 0
    max_scatter_error = 0.0
    token_count_expected = int(final_header["prompt_token_count"])
    if (
        int(header["prompt_token_count"]) != token_count_expected
        or header["captured_token_indices"] != f"0,{token_count_expected - 1}"
    ):
        raise ValueError("bounded token positions differ from the pinned prompt")
    for order, record in enumerate(captured_records):
        required = {
            "weight_name",
            "weight_ggml_type_id",
            "input_width",
            "output_width",
            "expert_count",
            "selection_count",
            "token_indices",
            "expert_ids",
            "projection_hex",
        }
        if set(record) != required:
            raise ValueError("multi-token record fields differ from contract")
        name = record["weight_name"]
        names[name] += 1
        tensor = catalog.get(name)
        _width, rows, experts = tensor.shape
        selections = int(record["selection_count"])
        tokens = len(record["token_indices"].split(","))
        if (
            tensor.rank != 3
            or tensor.ggml_type_id != IQ4_NL_TYPE
            or tuple(tensor.shape)
            != (
                int(record["input_width"]),
                int(record["output_width"]),
                int(record["expert_count"]),
            )
            or tokens != 2
            or selections != 8
            or experts != 128
        ):
            raise ValueError(f"captured route dimensions mismatch source tensor {name}")
        ids = np.asarray([int(v) for v in record["expert_ids"].split(",")], dtype=np.int32)
        upstream = f32_values(record["projection_hex"])
        slots = tokens * selections
        if ids.size != slots or upstream.size != slots * rows:
            raise ValueError(f"multi-token route payload shape mismatch for {name}")
        if not np.isfinite(upstream).all() or np.any(ids < -1) or np.any(ids >= experts):
            raise ValueError(f"non-finite payload or invalid expert ID for {name}")

        reference = final_records[order]
        if reference["weight_name"] != name:
            raise ValueError("graph order differs from final-token pinned capture")
        final_ids = np.asarray([int(v) for v in reference["expert_ids"].split(",")], dtype=np.int32)
        final_out = f32_values(reference["projection_hex"])
        if (
            record["token_indices"] != f"0,{token_count_expected - 1}"
            or not np.array_equal(ids[-selections:], final_ids)
            or upstream[-selections * rows :].tobytes() != final_out.tobytes()
        ):
            raise ValueError(
                f"multi-token final slot differs from source-pinned capture for {name}"
            )

        inactive = ids == -1
        upstream_matrix = upstream.reshape(slots, rows)
        if np.any(upstream_matrix[inactive] != 0):
            raise ValueError(f"upstream inactive route is not zero for {name}")
        route_array = (ctypes.c_int32 * slots)(*ids.tolist())
        routes = (Route * int(np.count_nonzero(~inactive)))()
        group_offsets = (ctypes.c_uint64 * (experts + 1))()
        active = ctypes.c_uint64()
        inactive_count = ctypes.c_uint64()
        status = lib.inkling_moe_build_dispatch(
            route_array,
            experts,
            selections,
            tokens,
            rows,
            routes,
            len(routes),
            group_offsets,
            experts + 1,
            ctypes.byref(active),
            ctypes.byref(inactive_count),
        )
        if (
            status
            or active.value != len(routes)
            or inactive_count.value != int(np.count_nonzero(inactive))
        ):
            raise ValueError(f"dispatch API rejected captured routes for {name}: {status}")

        expected = [
            (expert, token, selection, token * selections + selection)
            for expert in range(experts)
            for token in range(tokens)
            for selection in range(selections)
            if ids[token * selections + selection] == expert
        ]
        if len(expected) != len(routes):
            raise ValueError(f"dispatch route count differs from independent oracle for {name}")
        for route, (expert, token, selection, slot) in zip(routes, expected, strict=False):
            if (route.expert_id, route.token_index, route.selection_index, route.output_slot) != (
                expert,
                token,
                selection,
                slot,
            ):
                raise ValueError(
                    f"expert group ordering differs from independent oracle for {name}"
                )

        grouped = np.empty((active.value, rows), dtype=np.float32)
        for route_index, route in enumerate(routes):
            grouped[route_index] = upstream_matrix[route.output_slot]
        output = np.empty((slots, rows), dtype=np.float32)
        scatter_status = lib.inkling_moe_scatter_outputs(
            routes,
            active.value,
            grouped.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            selections,
            tokens,
            rows,
            output.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if scatter_status:
            raise ValueError(
                f"dispatch scatter rejected captured routes for {name}: {scatter_status}"
            )
        error = float(np.max(np.abs(output - upstream_matrix)))
        if error != 0.0:
            raise ValueError(f"group/scatter output differs from upstream for {name}: {error}")
        active_total += int(active.value)
        inactive_total += int(inactive_count.value)
        compared_values += slots * rows
        max_scatter_error = max(max_scatter_error, error)

    if len(names) != 21 or sum(names.values()) != 45:
        raise ValueError("graph coverage differs from expected IQ4_NL nodes/tensors")
    for name, count in names.items():
        if count != expected_occurrences(name):
            raise ValueError(f"unexpected repeated node count for {name}")
    return {
        "trace_sha256": trace_hash,
        "source_capture_sha256": header["source_capture_sha256"],
        "final_token_reference_sha256": final_hash,
        "pinned_llama_cpp_revision": "171527522610996f5f0acf12334e185156ca8f44",
        "model_sha256": MODEL_SHA256,
        "prompt": final_header["prompt"],
        "prompt_token_count": token_count_expected,
        "captured_token_indices": [0, token_count_expected - 1],
        "indexed_nodes": sum(names.values()),
        "iq4_nl_tensors": len(names),
        "active_routes": active_total,
        "inactive_routes": inactive_total,
        "upstream_output_values_scattered": compared_values,
        "max_scatter_abs_error": max_scatter_error,
        "all_final_token_payloads_match_pinned_reference": True,
        "performance_claim": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--final-token-reference", type=Path, required=True)
    parser.add_argument("--dispatch-lib", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.trace, args.final_token_reference, args.dispatch_lib)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS multi-token indexed dispatch: {result['indexed_nodes']} nodes, "
        f"positions {result['captured_token_indices']}, {result['active_routes']} active routes, "
        f"{result['inactive_routes']} inactive; exact grouped scatter"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
