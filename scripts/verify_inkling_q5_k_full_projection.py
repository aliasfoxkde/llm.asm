#!/usr/bin/env python3
"""Stream the pinned Inkling Q5_K output matrix and compare its full logits vector."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from gguf_q5_k import BLOCK_BYTES, QK_K, decode_q5_k
from inkling_tensor_views import InklingTensorCatalog, VerifiedTensorPayloads
from verify_inkling_q5_k_model_projection import parse_capture

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/history/evidence"
ORACLE = ROOT / "scripts/reference/q5_k_projection_oracle.c"
MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
EXPECTED_ROWS = 200058
CHUNK_ROWS = 1024
LOGIT_TOLERANCE = 5e-3
PYTHON_C_TOLERANCE = 5e-3


def load_catalog() -> InklingTensorCatalog:
    def read(name):
        return json.loads((EVIDENCE / name).read_text())

    return InklingTensorCatalog.from_evidence(
        read("2026-12-04-inkling-model-manifest.json"),
        read("2026-12-04-t5500-inkling-iq3s-runtime-tensors.json"),
        read("2026-12-05-p1-132-inkling-sidecar-v1.json"),
        read("2026-12-05-p1-122-inkling-tensor-role-map.json"),
    )


def compile_oracle(directory: Path):
    library = directory / "libq5_k_projection.so"
    subprocess.run(
        [
            "gcc",
            "-O2",
            "-ffp-contract=off",
            "-std=gnu11",
            "-shared",
            "-fPIC",
            str(ORACLE),
            "-o",
            str(library),
        ],
        check=True,
    )
    oracle = ctypes.CDLL(str(library)).q5_k_matvec_rows
    oracle.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    oracle.restype = ctypes.c_int
    return oracle


def python_ordered_matvec(decoded: np.ndarray, activation: np.ndarray) -> np.ndarray:
    if decoded.ndim != 2 or decoded.shape[1] != activation.size:
        raise ValueError("decoded row matrix and activation dimensions differ")
    # NumPy's float32 matrix-vector path is an independent implementation of the
    # scalar C oracle and avoids hundreds of thousands of Python-level ufuncs.
    return np.asarray(decoded @ activation)


def quantize_q8_k_activation(activation: np.ndarray) -> np.ndarray:
    """Match ggml's Q8_K block quantization before Q5_K x Q8_K matmul."""
    if activation.size % QK_K:
        raise ValueError("activation width must contain complete Q8_K blocks")
    quantized = np.empty_like(activation, dtype=np.float32)
    for first in range(0, activation.size, QK_K):
        block = activation[first : first + QK_K]
        maximum = np.float32(0.0)
        signed_maximum = np.float32(0.0)
        for value in block:
            absolute = np.float32(abs(value))
            if absolute > maximum:
                maximum = absolute
                signed_maximum = value
        if maximum == 0:
            quantized[first : first + QK_K] = 0
            continue
        inverse_scale = np.float32(np.float32(-127.0) / signed_maximum)
        scale = np.float32(np.float32(1.0) / inverse_scale)
        # ggml nearest_int uses the processor's current nearest-even rounding mode.
        codes = np.rint(block * inverse_scale).clip(-127, 127).astype(np.int8)
        quantized[first : first + QK_K] = codes.astype(np.float32) * scale
    return quantized


def verify_full_projection(model: Path, capture_path: Path, upstream_logits_path: Path) -> dict:
    if sys.byteorder != "little":
        raise ValueError(
            "the pinned GGUF and raw upstream logits evidence require a little-endian host"
        )
    activation, captured_logit0, capture_meta = parse_capture(capture_path)
    projection_activation = quantize_q8_k_activation(activation)
    if int(capture_meta.get("output_logit_count", "-1")) != EXPECTED_ROWS:
        raise ValueError("upstream fixture did not capture the complete unpadded vocabulary logits")
    logits_bytes_expected = EXPECTED_ROWS * np.dtype("<f4").itemsize
    if upstream_logits_path.stat().st_size != logits_bytes_expected:
        raise ValueError(f"upstream logits file size mismatch: expected {logits_bytes_expected}")
    upstream_logits = np.fromfile(upstream_logits_path, dtype="<f4")
    if upstream_logits.size != EXPECTED_ROWS or not np.isfinite(upstream_logits).all():
        raise ValueError("upstream logits are incomplete or contain non-finite values")
    if float(upstream_logits[0]) != captured_logit0:
        raise ValueError("binary upstream token-0 logit differs from the scalar capture record")

    catalog = load_catalog()
    tensor = catalog.get("output.weight")
    if (
        tensor.ggml_type_id != 13
        or tensor.ggml_type_name != "Q5_K"
        or tensor.shape != (2304, 201024)
        or tensor.shape[1] < EXPECTED_ROWS
    ):
        raise ValueError(
            "pinned output.weight layout differs from the verified Q5_K projection contract"
        )
    width = tensor.shape[0]
    if width % QK_K:
        raise ValueError("output row width is not Q5_K block aligned")
    blocks_per_row = width // QK_K
    row_bytes = blocks_per_row * BLOCK_BYTES
    if tensor.byte_size != tensor.shape[1] * row_bytes:
        raise ValueError("output tensor byte size disagrees with Q5_K row layout")

    python_values = np.empty(EXPECTED_ROWS, dtype=np.float32)
    c_values = np.empty(EXPECTED_ROWS, dtype=np.float32)
    payload_hasher = hashlib.sha256()
    max_payload_chunk = max_decoded_chunk = max_working_chunk = 0
    chunk_count = 0
    with tempfile.TemporaryDirectory(prefix="inkling-q5-full-matvec-") as tmp:
        oracle = compile_oracle(Path(tmp))
        with VerifiedTensorPayloads(catalog, model) as reader:
            if reader.source_sha256 != MODEL_SHA256:
                raise ValueError("source model SHA256 differs from the pinned IQ3_S asset")
            for first_row in range(0, EXPECTED_ROWS, CHUNK_ROWS):
                nrows = min(CHUNK_ROWS, EXPECTED_ROWS - first_row)
                length = nrows * row_bytes
                raw = reader.read_range("output.weight", first_row * row_bytes, length)
                payload_hasher.update(raw)
                decoded = decode_q5_k(raw, (nrows, width)).reshape(nrows, width)
                py_chunk = python_ordered_matvec(decoded, projection_activation)
                raw_buffer = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
                activation_buffer = (ctypes.c_float * width).from_buffer_copy(
                    projection_activation.tobytes()
                )
                c_buffer = (ctypes.c_float * nrows)()
                if oracle(raw_buffer, nrows, blocks_per_row, activation_buffer, c_buffer) != 0:
                    raise ValueError(
                        f"compiled C oracle rejected output rows beginning at {first_row}"
                    )
                c_chunk = np.ctypeslib.as_array(c_buffer).copy()
                python_values[first_row : first_row + nrows] = py_chunk
                c_values[first_row : first_row + nrows] = c_chunk
                max_payload_chunk = max(max_payload_chunk, len(raw))
                max_decoded_chunk = max(max_decoded_chunk, decoded.nbytes)
                max_working_chunk = max(
                    max_working_chunk, len(raw) + decoded.nbytes + py_chunk.nbytes + c_chunk.nbytes
                )
                chunk_count += 1

    python_c_error = np.abs(python_values - c_values)
    if np.any(python_c_error > PYTHON_C_TOLERANCE):
        index = int(np.argmax(python_c_error))
        raise ValueError(f"Python/C projection error {python_c_error[index]} at output row {index}")
    cap = np.float32(30.0)
    softcapped = np.float32(cap * np.tanh(np.float32(python_values / cap)))
    logit_error = np.abs(softcapped - upstream_logits)
    if np.any(logit_error > LOGIT_TOLERANCE):
        index = int(np.argmax(logit_error))
        raise ValueError(f"softcapped logit error {logit_error[index]} at vocabulary token {index}")
    p95_error = float(np.quantile(logit_error, 0.95))
    return {
        "schema": "llm.asm.inkling-q5-k-full-output-projection",
        "schema_version": 1,
        "source_file": model.name,
        "source_sha256": MODEL_SHA256,
        "tensor": tensor.name,
        "tensor_type": tensor.ggml_type_name,
        "tensor_shape_gguf_order": list(tensor.shape),
        "rows_compared": EXPECTED_ROWS,
        "row_width": width,
        "unpadded_vocab_size": EXPECTED_ROWS,
        "row_bytes": row_bytes,
        "q5_k_blocks_per_row": blocks_per_row,
        "rows_per_chunk": CHUNK_ROWS,
        "chunks": chunk_count,
        "output_weight_payload_bytes_read": EXPECTED_ROWS * row_bytes,
        "output_weight_rows_sha256": payload_hasher.hexdigest(),
        "upstream_logits_bytes": upstream_logits_path.stat().st_size,
        "upstream_logits_sha256": hashlib.sha256(upstream_logits.tobytes()).hexdigest(),
        "activation_sha256": hashlib.sha256(activation.tobytes()).hexdigest(),
        "q8_k_dequantized_activation_sha256": hashlib.sha256(
            projection_activation.tobytes()
        ).hexdigest(),
        "q8_k_activation_quantization": "pinned ggml quantize_row_q8_K_ref; 256 element blocks, nearest-even",
        "python_c_all_rows_within_tolerance": bool(np.all(python_c_error <= PYTHON_C_TOLERANCE)),
        "python_c_absolute_tolerance": PYTHON_C_TOLERANCE,
        "python_c_max_absolute_error": float(np.max(python_c_error)),
        "upstream_softcapped_logits_all_rows_within_tolerance": bool(
            np.all(logit_error <= LOGIT_TOLERANCE)
        ),
        "upstream_logit_absolute_tolerance": LOGIT_TOLERANCE,
        "upstream_logit_max_absolute_error": float(np.max(logit_error)),
        "upstream_logit_p95_absolute_error": p95_error,
        "max_payload_chunk_bytes": max_payload_chunk,
        "max_decoded_chunk_bytes": max_decoded_chunk,
        "max_accounted_projection_chunk_bytes": max_working_chunk,
        "full_tensor_materialized": False,
        "model_graph_or_performance_claim": False,
        "pinned_upstream_revision": "171527522610996f5f0acf12334e185156ca8f44",
        "fixed_prompt": capture_meta["prompt"],
        "capture_layer": int(capture_meta["capture_layer_id"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("upstream_logits", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify_full_projection(args.model, args.capture, args.upstream_logits)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS: {result['rows_compared']} output rows; Python/C max error "
        f"{result['python_c_max_absolute_error']:.7g}; upstream max logit error "
        f"{result['upstream_logit_max_absolute_error']:.7g}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
