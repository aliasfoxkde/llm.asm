#!/usr/bin/env python3
"""Verify one bounded Q5_K output row against an independent scalar C dot oracle."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from typing import cast

import numpy as np
from gguf_q5_k import BLOCK_BYTES, QK_K, decode_q5_k
from inkling_tensor_views import InklingTensorCatalog, VerifiedTensorPayloads

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/history/evidence"
ORACLE = ROOT / "scripts/reference/q5_k_projection_oracle.c"
MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"


def activation_vector(width: int) -> np.ndarray:
    """Small deterministic exactly representable FP32 inputs, independent of host RNG."""
    return np.fromiter(
        (((i * 37 + 11) % 257 - 128) / 128.0 for i in range(width)), dtype=np.float32, count=width
    )


def projection_python(decoded: np.ndarray, activation: np.ndarray) -> np.float32:
    if decoded.ndim != 1 or activation.ndim != 1 or decoded.size != activation.size:
        raise ValueError("decoded row and activation must be matching one-dimensional vectors")
    acc = np.float32(0.0)
    for weight, value in zip(decoded, activation, strict=False):
        acc = np.float32(acc + np.float32(weight * value))
    return cast(np.float32, acc)


def verify_row(
    model: Path,
    row_index: int = 0,
    activation_override: np.ndarray | None = None,
    upstream_logit: float | None = None,
) -> dict:
    manifest = json.loads((EVIDENCE / "2026-12-04-inkling-model-manifest.json").read_text())
    inventory = json.loads(
        (EVIDENCE / "2026-12-04-t5500-inkling-iq3s-runtime-tensors.json").read_text()
    )
    sidecar = json.loads((EVIDENCE / "2026-12-05-p1-132-inkling-sidecar-v1.json").read_text())
    role_map = json.loads((EVIDENCE / "2026-12-05-p1-122-inkling-tensor-role-map.json").read_text())
    catalog = InklingTensorCatalog.from_evidence(manifest, inventory, sidecar, role_map)
    tensor = catalog.get("output.weight")
    if tensor.ggml_type_id != 13 or tensor.ggml_type_name != "Q5_K" or tensor.rank != 2:
        raise ValueError("pinned output.weight is not a rank-2 Q5_K tensor")
    width, rows = tensor.shape
    if not isinstance(row_index, int) or row_index < 0 or row_index >= rows:
        raise ValueError(f"row index must be in [0, {rows})")
    if width % QK_K:
        raise ValueError("contiguous GGUF row width is not Q5_K block aligned")
    blocks_per_row = width // QK_K
    row_bytes = blocks_per_row * BLOCK_BYTES
    if tensor.byte_size != rows * row_bytes:
        raise ValueError("validated tensor byte size disagrees with row-major Q5_K layout")

    with VerifiedTensorPayloads(catalog, model) as reader:
        if reader.source_sha256 != MODEL_SHA256:
            raise ValueError("source model SHA256 differs from the pinned IQ3_S asset")
        raw = reader.read_range("output.weight", row_index * row_bytes, row_bytes)
        source_sha = reader.source_sha256

    decoded = decode_q5_k(raw, (width,)).reshape(-1)
    activation = (
        activation_vector(width)
        if activation_override is None
        else np.asarray(activation_override, dtype=np.float32)
    )
    if activation.ndim != 1 or activation.size != width or not np.isfinite(activation).all():
        raise ValueError(f"activation must contain {width} finite FP32 values")
    py_projection = projection_python(decoded, activation)
    with tempfile.TemporaryDirectory(prefix="inkling-q5-row-") as tmp:
        library = Path(tmp) / "libq5_projection.so"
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
        oracle = ctypes.CDLL(str(library)).q5_k_row_projection
        oracle.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        oracle.restype = ctypes.c_int
        raw_buf = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        act_buf = (ctypes.c_float * width).from_buffer_copy(activation.tobytes())
        c_projection = ctypes.c_float()
        if oracle(raw_buf, blocks_per_row, act_buf, ctypes.byref(c_projection)) != 0:
            raise ValueError("compiled C projection oracle rejected the row")
    py_bits = int(np.asarray(py_projection).view(np.uint32))
    c_bits = int(np.asarray(c_projection.value, dtype=np.float32).view(np.uint32))
    if py_bits != c_bits:
        raise ValueError(f"Python/C projection mismatch: 0x{py_bits:08x} vs 0x{c_bits:08x}")
    logit_check = None
    if upstream_logit is not None:
        cap = np.float32(30.0)
        softcapped = np.float32(cap * np.tanh(np.float32(py_projection / cap)))
        error = abs(float(softcapped) - float(upstream_logit))
        if error > 5e-3:
            raise ValueError(
                f"softcapped row dot differs from upstream token-0 logit by {error:.7g}"
            )
        logit_check = {
            "upstream_logit_token_id": 0,
            "upstream_logit_f32": float(upstream_logit),
            "python_row_dot_after_softcap_f32": float(softcapped),
            "absolute_error": error,
            "absolute_tolerance": 5e-3,
            "matched": True,
        }
    return {
        "schema": "llm.asm.inkling-q5-k-row-projection",
        "schema_version": 1,
        "source_file": model.name,
        "source_sha256": source_sha,
        "tensor": tensor.name,
        "tensor_type": tensor.ggml_type_name,
        "tensor_shape_gguf_order": list(tensor.shape),
        "row_index": row_index,
        "row_width": width,
        "row_count": rows,
        "row_byte_offset_relative": row_index * row_bytes,
        "row_bytes_read": len(raw),
        "q5_k_blocks": blocks_per_row,
        "row_payload_sha256": hashlib.sha256(raw).hexdigest(),
        "activation": (
            "model-derived final RMS-normalized hidden state"
            if activation_override is not None
            else "((i*37+11)%257-128)/128, FP32"
        ),
        "activation_sha256": hashlib.sha256(activation.tobytes()).hexdigest(),
        "python_projection_f32": float(py_projection),
        "compiled_c_projection_f32": float(c_projection.value),
        "projection_bits_hex": f"0x{py_bits:08x}",
        "python_c_bitwise_equal": True,
        "upstream_output_row_logit_check": logit_check,
        "full_tensor_materialized": False,
        "model_inference_or_performance_claim": False,
        "oracle": "independent compiled scalar transcription of pinned GGML Q5_K block decode and ordered FP32 dot",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--row", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify_row(args.model, args.row)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS: {result['tensor']} row {result['row_index']} ({result['row_bytes_read']} bytes), "
        f"projection {result['projection_bits_hex']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
