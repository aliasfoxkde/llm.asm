#!/usr/bin/env python3
"""Validate captured IQ4_NL MUL_MAT_ID expert rows with pinned Q8_0 packing."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
from pathlib import Path

import numpy as np

from ggml_q8_0 import quantize_q8_0
from inkling_tensor_views import VerifiedTensorPayloads
from test_q5_k_q8_k_matvec import MODEL_SHA256, load_catalog
from verify_inkling_iq4_nl_moe_trace import PROMPT, expected_occurrences, parse_trace

ROOT = Path(__file__).resolve().parents[1]
TOLERANCE = 0.005
CHUNK_ROWS = 1024


def c_quantize(binary: Path, activation: np.ndarray) -> bytes:
    if activation.size == 0 or activation.size % 32:
        raise ValueError("Q8_0 activation must contain complete 32-value blocks")
    payload = struct.pack("<I", activation.size // 32) + activation.astype("<f4").tobytes()
    result = subprocess.run(
        [str(binary), "--quantize"], input=payload, capture_output=True, timeout=30
    )
    if result.returncode:
        raise RuntimeError(
            f"Q8_0 source quantizer failed: {result.stderr.decode(errors='replace')}"
        )
    return result.stdout


def verify(trace_path: Path, model_path: Path, runtime: Path) -> dict:
    trace_bytes = trace_path.read_bytes()
    header, records = parse_trace(trace_path)
    if header["prompt"] != PROMPT:
        raise ValueError("prompt differs from fixed prompt")
    catalog = load_catalog()
    counts = {
        name: sum(r["weight_name"] == name for r in records)
        for name in {r["weight_name"] for r in records}
    }
    for name, count in counts.items():
        if count != expected_occurrences(name):
            raise ValueError(f"unexpected graph occurrence count for {name}")

    all_c_errors: list[float] = []
    all_upstream_errors: list[float] = []
    all_payload_bytes: list[int] = []
    result_records = []
    active_routes = 0
    with VerifiedTensorPayloads(catalog, model_path) as reader:
        if reader.source_sha256 != MODEL_SHA256:
            raise ValueError("source model digest differs from pinned IQ3_S fixture")
        for order, record in enumerate(records):
            name = record["weight_name"]
            tensor = catalog.get(name)
            width, rows, experts = tensor.shape
            if tensor.rank != 3 or width % 32 or tensor.ggml_type_id != 20:
                raise ValueError(f"unexpected IQ4_NL tensor layout: {name}")
            row_blocks = width // 32
            row_bytes = row_blocks * 18
            expert_bytes = rows * row_bytes
            if tensor.byte_size != expert_bytes * experts:
                raise ValueError(f"source byte size differs from expert-slice layout: {name}")
            ids = [int(v) for v in record["expert_ids"].split(",")]
            activations = np.asarray(
                [float.fromhex(v) for v in record["activation_hex"].split(",")], dtype=np.float32
            )
            upstream_all = np.asarray(
                [float.fromhex(v) for v in record["projection_hex"].split(",")], dtype=np.float32
            )
            selection_count = len(ids)
            if (
                activations.size != width * selection_count
                or upstream_all.size != rows * selection_count
            ):
                raise ValueError(f"captured expert route vectors differ in shape: {name}")
            for slot, expert in enumerate(ids):
                if expert < 0:
                    continue
                activation = activations[slot * width : (slot + 1) * width]
                upstream = upstream_all[slot * rows : (slot + 1) * rows]
                q8 = quantize_q8_0(activation)
                if q8 != c_quantize(runtime, activation):
                    raise ValueError(
                        f"Python Q8_0 packing differs from pinned C transcription: {name} expert {expert}"
                    )
                actual = np.empty(rows, dtype=np.float32)
                reference = np.empty_like(actual)
                payload_hash = hashlib.sha256()
                for first in range(0, rows, CHUNK_ROWS):
                    count = min(CHUNK_ROWS, rows - first)
                    packed = reader.read_range(
                        name, expert * expert_bytes + first * row_bytes, count * row_bytes
                    )
                    payload_hash.update(packed)
                    all_payload_bytes.append(len(packed))
                    protocol = (
                        struct.pack("<IQQQQ", row_blocks, rows, first, count, len(packed))
                        + packed
                        + q8
                    )
                    completed = subprocess.run(
                        [str(runtime)], input=protocol, capture_output=True, timeout=60
                    )
                    if completed.returncode:
                        raise RuntimeError(
                            f"typed IQ4_NL projection failed for {name}, expert {expert}, rows {first}:{first + count}: {completed.stderr.decode(errors='replace')}"
                        )
                    pairs = np.frombuffer(completed.stdout, dtype="<f4")
                    if pairs.size != count * 2:
                        raise AssertionError("operator returned invalid result vector")
                    pairs = pairs.reshape(count, 2)
                    actual[first : first + count] = pairs[:, 0]
                    reference[first : first + count] = pairs[:, 1]
                c_error = np.abs(actual - reference)
                upstream_error = np.abs(actual - upstream)
                if np.any(c_error > 1e-6):
                    raise AssertionError(f"assembly/C mismatch at {name} expert {expert}")
                if np.any(upstream_error > TOLERANCE):
                    row = int(np.argmax(upstream_error))
                    raise AssertionError(
                        f"upstream mismatch at {name} expert {expert} row {row}: {upstream_error[row]}"
                    )
                active_routes += 1
                all_c_errors.append(float(c_error.max()))
                all_upstream_errors.append(float(upstream_error.max()))
                result_records.append(
                    {
                        "graph_order": order,
                        "weight": name,
                        "expert_id": expert,
                        "selection_slot": slot,
                        "rows": rows,
                        "activation_sha256": hashlib.sha256(activation.tobytes()).hexdigest(),
                        "q8_0_sha256": hashlib.sha256(q8).hexdigest(),
                        "selected_expert_payload_sha256": payload_hash.hexdigest(),
                        "assembly_c_max_absolute_error": float(c_error.max()),
                        "upstream_max_absolute_error": float(upstream_error.max()),
                        "chunk_rows": CHUNK_ROWS,
                    }
                )

    return {
        "pinned_llama_cpp_revision": "171527522610996f5f0acf12334e185156ca8f44",
        "model_sha256": MODEL_SHA256,
        "trace_sha256": hashlib.sha256(trace_bytes).hexdigest(),
        "prompt": PROMPT,
        "prompt_token_count": int(header["prompt_token_count"]),
        "iq4_nl_matrix_nodes": len(records),
        "active_expert_routes_validated": active_routes,
        "unique_iq4_nl_tensors": len(counts),
        "activation_format": "Q8_0, 32 values/34 bytes",
        "q8_0_packer": "Python port byte-equal to pinned reference C transcription",
        "assembly_c_max_absolute_error": max(all_c_errors),
        "upstream_max_absolute_error": max(all_upstream_errors),
        "upstream_tolerance": TOLERANCE,
        "max_chunk_payload_bytes": max(all_payload_bytes),
        "payload_reads_bounded": True,
        "full_inkling_runtime_claim": False,
        "performance_claim": False,
        "records": result_records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, default=ROOT / "build/test_iq4_nl_runtime")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.trace, args.model, args.runtime)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS IQ4_NL×Q8_0 expert projections: {result['active_expert_routes_validated']} routes; "
        f"assembly/C max {result['assembly_c_max_absolute_error']:.7g}; "
        f"upstream max {result['upstream_max_absolute_error']:.7g}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
