#!/usr/bin/env python3
"""Validate Q5_K x Q8_K row-range matvecs, optionally against the full model head."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
from ggml_q8_k import BLOCK_BYTES as Q8_K_BLOCK_BYTES
from ggml_q8_k import dequantize_q8_k, quantize_q8_k

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gguf_q5_k import BLOCK_BYTES as Q5_K_BLOCK_BYTES  # noqa: E402
from gguf_q5_k import QK_K  # noqa: E402
from inkling_tensor_views import VerifiedTensorPayloads  # noqa: E402
from verify_inkling_q5_k_full_projection import load_catalog, quantize_q8_k_activation  # noqa: E402
from verify_inkling_q5_k_model_projection import parse_capture  # noqa: E402

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
ROWS = 200058
CHUNK_ROWS = 1024
ROW_BYTES = 9 * Q5_K_BLOCK_BYTES
TOLERANCE = 0.005
EVIDENCE = ROOT / "docs/history/evidence"


def quantize_with_assembly(binary: Path, activation: np.ndarray) -> bytes:
    if activation.size == 0 or activation.size % QK_K:
        raise ValueError("activation must contain complete Q8_K blocks")
    nblocks = activation.size // QK_K
    payload = struct.pack("<I", nblocks) + np.asarray(activation, dtype="<f4").tobytes()
    completed = subprocess.run(
        [str(binary), "--quantize"], input=payload, capture_output=True, timeout=20
    )
    if completed.returncode:
        raise RuntimeError(
            f"assembly quantizer exited {completed.returncode}: "
            f"{completed.stderr.decode(errors='replace')}"
        )
    packed_bytes = nblocks * Q8_K_BLOCK_BYTES
    if len(completed.stdout) != packed_bytes * 2:
        raise AssertionError("assembly quantizer returned an invalid packed-block payload")
    assembly, c_reference = completed.stdout[:packed_bytes], completed.stdout[packed_bytes:]
    if assembly != c_reference:
        raise AssertionError("assembly Q8_K quantizer differs from its C reference")
    return bytes(assembly)


def invoke(
    binary: Path,
    matrix: bytes,
    q8: bytes,
    nblocks: int,
    total_rows: int,
    first_row: int,
    row_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    row_bytes = nblocks * Q5_K_BLOCK_BYTES
    if len(matrix) != row_count * row_bytes:
        raise ValueError("matvec input must contain exactly the requested bounded row range")
    payload = (
        struct.pack("<IIIII", nblocks, total_rows, first_row, row_count, row_count) + matrix + q8
    )
    completed = subprocess.run(
        [str(binary), "--matvec"], input=payload, capture_output=True, timeout=120
    )
    if completed.returncode:
        raise RuntimeError(
            f"matvec harness exited {completed.returncode}: "
            f"{completed.stderr.decode(errors='replace')}"
        )
    values = np.frombuffer(completed.stdout, dtype="<f4")
    if values.size != row_count * 2:
        raise AssertionError(f"expected {row_count * 2} interleaved results, got {values.size}")
    pairs = values.reshape(row_count, 2)
    return pairs[:, 0].copy(), pairs[:, 1].copy()


def synthetic_cases(binary: Path) -> dict:
    rng = np.random.default_rng(0x516B4D)
    nblocks, rows = 9, 7
    matrix = bytearray(
        rng.integers(0, 256, rows * nblocks * Q5_K_BLOCK_BYTES, dtype=np.uint8).tobytes()
    )
    for row in range(rows):
        for block in range(nblocks):
            offset = (row * nblocks + block) * Q5_K_BLOCK_BYTES
            matrix[offset : offset + 4] = struct.pack("<ee", 0.5 + block / 32, block / 64)
    q8 = quantize_q8_k(rng.normal(0.0, 0.9, nblocks * QK_K).astype(np.float32))
    max_error = 0.0
    cases = [(0, rows), (2, 4), (rows - 1, 1)]
    for first, count in cases:
        first_byte = first * nblocks * Q5_K_BLOCK_BYTES
        chunk = bytes(matrix[first_byte : first_byte + count * nblocks * Q5_K_BLOCK_BYTES])
        asm, ref = invoke(binary, chunk, q8, nblocks, rows, first, count)
        error = np.abs(asm - ref)
        max_error = max(max_error, float(error.max()))
        if np.any(error > 2e-4 + 2e-6 * np.abs(ref)):
            raise AssertionError(
                f"synthetic row range {first}:{first + count} differs from C oracle"
            )
    invalid = subprocess.run([str(binary), "--invalid-matvec"], capture_output=True, timeout=5)
    if invalid.returncode:
        raise AssertionError(f"invalid matvec argument cases failed ({invalid.returncode})")
    invalid_view = subprocess.run([str(binary), "--invalid-view"], capture_output=True, timeout=5)
    if invalid_view.returncode:
        raise AssertionError(f"invalid tensor-view cases failed ({invalid_view.returncode})")
    return {
        "matrix_rows": rows,
        "nblocks_per_row": nblocks,
        "row_ranges_tested": cases,
        "max_assembly_c_absolute_error": max_error,
        "invalid_ranges_and_dimensions": "passed",
        "typed_tensor_view_contract": "Q5_K type, rank, width, byte sizes and row ranges validated",
    }


def verify_model(binary: Path, model: Path) -> dict:
    activation, _, _ = parse_capture(EVIDENCE / "2026-12-05-p1-165-head-activation.tsv")
    if (
        hashlib.sha256(activation.tobytes()).hexdigest()
        != "172bee0b41909a65c7acfb9184126d88617d5d9ea9616eeebfc9d2df5d037335"
    ):
        raise ValueError("P1.165 captured activation SHA256 mismatch")
    q8 = quantize_with_assembly(binary, activation)
    if q8 != quantize_q8_k(activation):
        raise ValueError("assembly Q8_K blocks differ from the Python packer")
    if not np.array_equal(
        dequantize_q8_k(q8, activation.size), quantize_q8_k_activation(activation)
    ):
        raise ValueError("packed Q8_K activation differs from the P1.166 reference path")
    upstream_path = EVIDENCE / "2026-12-05-p1-166-upstream-logits.f32"
    upstream_manifest = json.loads(
        (EVIDENCE / "2026-12-05-p1-166-full-projection.json").read_text()
    )
    if (
        hashlib.sha256(upstream_path.read_bytes()).hexdigest()
        != upstream_manifest["upstream_logits_sha256"]
    ):
        raise ValueError("P1.166 upstream logits SHA256 mismatch")
    upstream = np.fromfile(upstream_path, dtype="<f4")
    if upstream.size != ROWS or not np.isfinite(upstream).all():
        raise ValueError("upstream logits do not contain the expected finite vocabulary vector")

    catalog = load_catalog()
    tensor = catalog.get("output.weight")
    if tensor.ggml_type_id != 13 or tensor.shape != (2304, 201024):
        raise ValueError("output.weight differs from the pinned Q5_K layout")
    asm_logits = np.empty(ROWS, dtype=np.float32)
    c_logits = np.empty(ROWS, dtype=np.float32)
    payload_hash = hashlib.sha256()
    max_payload = max_results = 0
    chunks = 0
    with VerifiedTensorPayloads(catalog, model) as reader:
        if reader.source_sha256 != MODEL_SHA256:
            raise ValueError("source model SHA256 differs from pinned IQ3_S artifact")
        for first in range(0, ROWS, CHUNK_ROWS):
            nrows = min(CHUNK_ROWS, ROWS - first)
            payload = reader.read_range("output.weight", first * ROW_BYTES, nrows * ROW_BYTES)
            payload_hash.update(payload)
            actual, reference = invoke(binary, payload, q8, 9, ROWS, first, nrows)
            asm_logits[first : first + nrows] = actual
            c_logits[first : first + nrows] = reference
            max_payload = max(max_payload, len(payload))
            max_results = max(max_results, nrows * 2 * np.dtype("<f4").itemsize)
            chunks += 1

    if payload_hash.hexdigest() != upstream_manifest["output_weight_rows_sha256"]:
        raise ValueError("streamed Q5_K row bytes differ from P1.166 evidence")
    py_c_error = np.abs(asm_logits - c_logits)
    capped = np.float32(30.0 * np.tanh(asm_logits / np.float32(30.0)))
    upstream_error = np.abs(capped - upstream)
    if np.any(py_c_error > 2e-4 + 2e-6 * np.abs(c_logits)):
        index = int(np.argmax(py_c_error))
        raise AssertionError(f"assembly/C mismatch {py_c_error[index]} at row {index}")
    if np.any(upstream_error > TOLERANCE):
        index = int(np.argmax(upstream_error))
        raise AssertionError(f"upstream mismatch {upstream_error[index]} at token {index}")
    return {
        "source_sha256": MODEL_SHA256,
        "tensor": tensor.name,
        "tensor_type": tensor.ggml_type_name,
        "tensor_shape_gguf_order": list(tensor.shape),
        "rows_compared": ROWS,
        "row_width": tensor.shape[0],
        "unpadded_vocab_size": ROWS,
        "row_bytes": ROW_BYTES,
        "q5_k_blocks_per_row": 9,
        "typed_q5_k_view_runtime_api": "inkling_q5_k_project_range",
        "rows_per_chunk": CHUNK_ROWS,
        "chunks": chunks,
        "output_weight_payload_bytes_read": ROWS * ROW_BYTES,
        "output_weight_rows_sha256": payload_hash.hexdigest(),
        "upstream_logits_sha256": upstream_manifest["upstream_logits_sha256"],
        "activation_sha256": hashlib.sha256(activation.tobytes()).hexdigest(),
        "q8_k_activation_sha256": hashlib.sha256(q8).hexdigest(),
        "q8_k_quantizer": "baseline-safe assembly, verified byte-for-byte against C and Python",
        "assembly_c_all_rows_within_tolerance": bool(
            np.all(py_c_error <= 2e-4 + 2e-6 * np.abs(c_logits))
        ),
        "assembly_c_max_absolute_error": float(py_c_error.max()),
        "upstream_softcapped_logits_all_rows_within_tolerance": bool(
            np.all(upstream_error <= TOLERANCE)
        ),
        "upstream_absolute_tolerance": TOLERANCE,
        "upstream_max_absolute_error": float(upstream_error.max()),
        "upstream_p95_absolute_error": float(np.quantile(upstream_error, 0.95)),
        "max_q5_k_payload_chunk_bytes": max_payload,
        "max_assembly_and_reference_result_chunk_bytes": max_results,
        "full_tensor_materialized": False,
        "graph_or_performance_claim": False,
        "pinned_upstream_revision": "171527522610996f5f0acf12334e185156ca8f44",
        "fixed_prompt": "What is 1 + 1?",
        "capture_layer": 48,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, default=ROOT / "build/test_q5_k_q8_k")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = {
        "synthetic": synthetic_cases(args.bin),
        "cpu_isa": "baseline x86-64 SSE2 only",
        "performance_claim": False,
    }
    if args.model:
        result["model_projection"] = verify_model(args.bin, args.model)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS Q5_K x Q8_K matvec row ranges: synthetic max assembly/C error "
        f"{result['synthetic']['max_assembly_c_absolute_error']:.7g}"  # type: ignore[index]
    )
    if "model_projection" in result:
        data = result["model_projection"]
        print(
            f"PASS full model matvec: {data['rows_compared']} rows; assembly/C max error "  # type: ignore[index]
            f"{data['assembly_c_max_absolute_error']:.7g}; upstream max logit error "  # type: ignore[index]
            f"{data['upstream_max_absolute_error']:.7g}"  # type: ignore[index]
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
