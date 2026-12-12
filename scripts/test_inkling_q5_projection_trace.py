#!/usr/bin/env python3
"""Validate one captured internal Q5_K projection against upstream and assembly."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
from pathlib import Path

import numpy as np

from ggml_q8_k import quantize_q8_k
from inkling_tensor_views import VerifiedTensorPayloads
from test_q5_k_q8_k_matvec import MODEL_SHA256, load_catalog, quantize_with_assembly

ROOT = Path(__file__).resolve().parents[1]
WEIGHT = "blk.0.attn_gate.weight"
PROMPT = "What is 1 + 1?"
TOLERANCE = 0.005


def parse_trace(path: Path) -> dict[str, str]:
    data = {}
    for line in path.read_text().splitlines():
        key, separator, value = line.partition("\t")
        if not separator or key in data:
            raise ValueError("trace has malformed or duplicate fields")
        data[key] = value
    required = {
        "format",
        "prompt",
        "prompt_token_count",
        "last_prompt_token_id",
        "weight_name",
        "weight_ggml_type_id",
        "input_width",
        "output_width",
        "captured_token_count",
        "activation_hex",
        "projection_hex",
    }
    if set(data) != required or data["format"] != "inkling-q5-projection-trace-v1":
        raise ValueError("trace fields or format differ from the pinned projection trace contract")
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--bin", type=Path, default=ROOT / "build/test_q5_k_q8_k")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    trace_bytes = args.trace.read_bytes()
    trace = parse_trace(args.trace)
    catalog = load_catalog()
    tensor = catalog.get(WEIGHT)
    if (
        trace["prompt"] != PROMPT
        or trace["weight_name"] != WEIGHT
        or trace["weight_ggml_type_id"] != str(tensor.ggml_type_id)
        or tensor.ggml_type_id != 13
        or tensor.shape != (2304, 3072)
        or trace["input_width"] != "2304"
        or trace["output_width"] != "3072"
    ):
        raise ValueError("captured projection metadata differs from pinned tensor contract")
    activation = np.asarray(
        [float.fromhex(value) for value in trace["activation_hex"].split(",")], dtype=np.float32
    )
    upstream = np.asarray(
        [float.fromhex(value) for value in trace["projection_hex"].split(",")], dtype=np.float32
    )
    if activation.size != tensor.shape[0] or upstream.size != tensor.shape[1]:
        raise ValueError("captured activation/output widths differ from the tensor shape")
    if not np.isfinite(activation).all() or not np.isfinite(upstream).all():
        raise ValueError("trace contains non-finite values")

    q8 = quantize_with_assembly(args.bin, activation)
    if q8 != quantize_q8_k(activation):
        raise ValueError("assembly Q8_K blocks differ from the Python reference")
    if len(q8) != 9 * 292:
        raise ValueError("projection activation must produce nine complete Q8_K blocks")
    with VerifiedTensorPayloads(catalog, args.model) as reader:
        if reader.source_sha256 != MODEL_SHA256:
            raise ValueError("pinned model source hash differs")
        packed = reader.read_range(WEIGHT, 0, tensor.byte_size)
    payload = (
        struct.pack("<IIIII", 9, tensor.shape[1], 0, tensor.shape[1], tensor.shape[1]) + packed + q8
    )
    completed = subprocess.run(
        [str(args.bin), "--matvec"], input=payload, capture_output=True, timeout=60
    )
    if completed.returncode:
        raise RuntimeError(
            f"typed Q5_K operator failed ({completed.returncode}): "
            f"{completed.stderr.decode(errors='replace')}"
        )
    values = np.frombuffer(completed.stdout, dtype="<f4")
    if values.size != tensor.shape[1] * 2:
        raise AssertionError("projection harness returned an invalid result vector")
    assembly, c_reference = values.reshape(-1, 2).T
    c_error = np.abs(assembly - c_reference)
    upstream_error = np.abs(assembly - upstream)
    if np.any(c_error > 2e-4 + 2e-6 * np.abs(c_reference)):
        raise AssertionError(f"assembly/C mismatch at row {int(np.argmax(c_error))}")
    if np.any(upstream_error > TOLERANCE):
        raise AssertionError(
            f"upstream mismatch at row {int(np.argmax(upstream_error))}: "
            f"{float(upstream_error.max())}"
        )

    result = {
        "model_sha256": MODEL_SHA256,
        "pinned_llama_cpp_revision": "171527522610996f5f0acf12334e185156ca8f44",
        "trace_sha256": hashlib.sha256(trace_bytes).hexdigest(),
        "tensor_payload_sha256": hashlib.sha256(packed).hexdigest(),
        "tensor": WEIGHT,
        "ggml_type_id": tensor.ggml_type_id,
        "shape_gguf_order": list(tensor.shape),
        "activation_values": int(activation.size),
        "activation_sha256": hashlib.sha256(activation.tobytes()).hexdigest(),
        "q8_k_activation_sha256": hashlib.sha256(q8).hexdigest(),
        "q8_k_quantizer": "baseline-safe assembly, byte-equal to Python Q8_K reference",
        "activation_origin": "pinned llama.cpp ggml backend evaluation callback at selected MUL_MAT input",
        "upstream_projection_values": int(upstream.size),
        "upstream_projection_sha256": hashlib.sha256(upstream.tobytes()).hexdigest(),
        "assembly_c_max_absolute_error": float(c_error.max()),
        "assembly_upstream_max_absolute_error": float(upstream_error.max()),
        "upstream_tolerance": TOLERANCE,
        "tensor_payload_bytes": len(packed),
        "full_model_runtime_claim": False,
        "performance_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS {WEIGHT}: {activation.size} input values, {upstream.size} rows; "
        f"assembly/C max error {c_error.max():.7g}, upstream max error {upstream_error.max():.7g}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
