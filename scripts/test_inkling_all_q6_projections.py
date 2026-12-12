#!/usr/bin/env python3
"""Validate every fixed-prompt Q6_K projection through the typed row-range API."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

from ggml_q8_k import quantize_q8_k
from inkling_tensor_views import VerifiedTensorPayloads
from test_q5_k_q8_k_matvec import MODEL_SHA256, load_catalog, quantize_with_assembly
from test_inkling_q5_projection_trace import TOLERANCE

ROOT = Path(__file__).resolve().parents[1]
PROMPT = "What is 1 + 1?"
FORMAT = "inkling-q6-projection-traces-v1"
Q6_TYPE = 14
Q6_BLOCK_BYTES = 210
CHUNK_ROWS = 1024


def parse_trace(path: Path) -> tuple[dict[str, str], list[dict[str, str]]]:
    lines = path.read_text().splitlines()
    if not lines or lines[0] != f"format\t{FORMAT}":
        raise ValueError("unsupported Q6_K projection trace format")
    header: dict[str, str] = {}
    records: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    for line in lines[1:]:
        key, separator, value = line.partition("\t")
        if not separator:
            raise ValueError("malformed trace field")
        if key == "record_start":
            if current is not None or value != str(len(records)):
                raise ValueError("duplicate, nested, or out-of-order trace record")
            current = {}
            continue
        target = header if current is None else current
        if key in target:
            raise ValueError(f"duplicate trace field: {key}")
        target[key] = value
        if key == "projection_hex":
            if current is None:
                raise ValueError("projection outside a record")
            records.append(current)
            current = None
    if current is not None:
        raise ValueError("unterminated trace record")
    if set(header) != {"prompt", "prompt_token_count", "last_prompt_token_id", "capture_count"}:
        raise ValueError("trace header differs from contract")
    if int(header["capture_count"]) != len(records):
        raise ValueError("record count differs from header")
    required = {
        "weight_name",
        "weight_ggml_type_id",
        "input_width",
        "output_width",
        "captured_token_count",
        "activation_hex",
        "projection_hex",
    }
    if any(set(record) != required for record in records):
        raise ValueError("projection record differs from contract")
    return header, records


def expected_occurrences(name: str) -> int:
    if name == "output.weight":
        return 1
    try:
        physical_layer = int(name.split(".", 2)[1])
    except (IndexError, ValueError) as exc:
        raise ValueError(f"invalid layer tensor name: {name}") from exc
    return 3 if 6 <= physical_layer < 18 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--bin", type=Path, default=ROOT / "build/test_q6_k_runtime")
    parser.add_argument("--quantizer", type=Path, default=ROOT / "build/test_q5_k_q8_k")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    trace_bytes = args.trace.read_bytes()
    header, records = parse_trace(args.trace)
    if header["prompt"] != PROMPT:
        raise ValueError("trace prompt differs from fixed prompt")
    catalog = load_catalog()
    expected_names = {
        view.name for view in catalog if view.ggml_type_id == Q6_TYPE and view.rank == 2
    }
    counts = Counter(record["weight_name"] for record in records)
    if set(counts) != expected_names:
        raise ValueError(
            f"Q6_K projection coverage differs: missing={sorted(expected_names - set(counts))}, extra={sorted(set(counts) - expected_names)}"
        )
    for name in expected_names:
        if counts[name] != expected_occurrences(name):
            raise ValueError(f"unexpected occurrence count for {name}: {counts[name]}")

    all_c_errors: list[float] = []
    all_upstream_errors: list[float] = []
    results = []
    with VerifiedTensorPayloads(catalog, args.model) as reader:
        if reader.source_sha256 != MODEL_SHA256:
            raise ValueError("pinned source model SHA256 differs")
        for order, record in enumerate(records):
            name = record["weight_name"]
            tensor = catalog.get(name)
            if (
                tensor.ggml_type_id != Q6_TYPE
                or tensor.rank != 2
                or tensor.shape[0] % 256
                or int(record["weight_ggml_type_id"]) != Q6_TYPE
                or int(record["input_width"]) != tensor.shape[0]
                or int(record["output_width"]) != tensor.shape[1]
                or int(record["captured_token_count"])
                != (1 if name == "output.weight" else int(header["prompt_token_count"]))
            ):
                raise ValueError(f"capture metadata differs from source tensor {name}")
            activation = np.asarray(
                [float.fromhex(v) for v in record["activation_hex"].split(",")], dtype=np.float32
            )
            upstream = np.asarray(
                [float.fromhex(v) for v in record["projection_hex"].split(",")], dtype=np.float32
            )
            if (
                activation.size != tensor.shape[0]
                or upstream.size != tensor.shape[1]
                or not np.isfinite(activation).all()
                or not np.isfinite(upstream).all()
            ):
                raise ValueError(f"capture values differ in shape or finiteness: {name}")
            q8 = quantize_with_assembly(args.quantizer, activation)
            if q8 != quantize_q8_k(activation):
                raise ValueError(f"assembly Q8_K differs from Python for {name}")
            nblocks = tensor.shape[0] // 256
            row_bytes = nblocks * Q6_BLOCK_BYTES
            actual = np.empty(tensor.shape[1], dtype=np.float32)
            reference = np.empty_like(actual)
            payload_hash = hashlib.sha256()
            for first in range(0, tensor.shape[1], CHUNK_ROWS):
                count = min(CHUNK_ROWS, tensor.shape[1] - first)
                packed = reader.read_range(name, first * row_bytes, count * row_bytes)
                payload_hash.update(packed)
                proto = (
                    struct.pack("<IQQQQ", nblocks, tensor.shape[1], first, count, len(packed))
                    + packed
                    + q8
                )
                completed = subprocess.run(
                    [str(args.bin)], input=proto, capture_output=True, timeout=60
                )
                if completed.returncode:
                    raise RuntimeError(
                        f"typed Q6_K range failed for {name} rows {first}:{first + count}: {completed.stderr.decode(errors='replace')}"
                    )
                pairs = np.frombuffer(completed.stdout, dtype="<f4")
                if pairs.size != count * 2:
                    raise AssertionError(f"invalid Q6_K result count for {name}")
                pairs = pairs.reshape(count, 2)
                actual[first : first + count], reference[first : first + count] = (
                    pairs[:, 0],
                    pairs[:, 1],
                )
            c_error = np.abs(actual - reference)
            upstream_error = np.abs(actual - upstream)
            if np.any(c_error > 2e-4 + 2e-6 * np.abs(reference)):
                raise AssertionError(f"assembly/C mismatch for {name} occurrence {order}")
            if np.any(upstream_error > TOLERANCE):
                raise AssertionError(
                    f"upstream mismatch for {name} occurrence {order}, max={upstream_error.max()}"
                )
            all_c_errors.append(float(c_error.max()))
            all_upstream_errors.append(float(upstream_error.max()))
            results.append(
                {
                    "graph_order": order,
                    "weight": name,
                    "weight_occurrence": sum(x["weight_name"] == name for x in records[:order]),
                    "activation_sha256": hashlib.sha256(activation.tobytes()).hexdigest(),
                    "q8_k_sha256": hashlib.sha256(q8).hexdigest(),
                    "tensor_payload_sha256": payload_hash.hexdigest(),
                    "assembly_c_max_absolute_error": float(c_error.max()),
                    "upstream_max_absolute_error": float(upstream_error.max()),
                    "rows_streamed": int(upstream.size),
                    "chunk_rows": CHUNK_ROWS,
                }
            )

    report = {
        "pinned_llama_cpp_revision": "171527522610996f5f0acf12334e185156ca8f44",
        "model_sha256": MODEL_SHA256,
        "trace_sha256": hashlib.sha256(trace_bytes).hexdigest(),
        "prompt": PROMPT,
        "prompt_token_count": int(header["prompt_token_count"]),
        "projection_uses": len(records),
        "unique_q6_k_tensors_used": len(counts),
        "q6_k_tensor_inventory_count": len(expected_names),
        "all_q6_k_tensors_observed": True,
        "assembly_c_max_absolute_error": max(all_c_errors),
        "upstream_max_absolute_error": max(all_upstream_errors),
        "upstream_tolerance": TOLERANCE,
        "max_row_payload_chunk_bytes": CHUNK_ROWS
        * max(tensor.shape[0] // 256 for tensor in catalog if tensor.name in expected_names)
        * Q6_BLOCK_BYTES,
        "tensor_payloads_streamed": True,
        "full_inkling_runtime_claim": False,
        "performance_claim": False,
        "records": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"PASS Q6_K graph projections: {len(records)} uses / {len(counts)} tensors; assembly/C max {max(all_c_errors):.7g}; upstream max {max(all_upstream_errors):.7g}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
