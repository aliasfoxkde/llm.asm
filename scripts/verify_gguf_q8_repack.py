#!/usr/bin/env python3
"""Repack one extracted Q8_0 tensor and verify split-row values/manifest."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from gguf_q2_to_asmbin import GGML_Q8_0, GGUF
from repack_gguf_q8_0 import repack_q8_0_split_rows
from tensor_conversion_manifest import build_q8_0_conversion_manifest


def verify(inventory: dict, tensor_name: str, source_payload: bytes) -> dict:
    tensor = next((item for item in inventory["tensors"] if item["name"] == tensor_name), None)
    if tensor is None or tensor.get("type_id") != GGML_Q8_0:
        raise ValueError("tensor is missing or not Q8_0")
    rows, columns = tensor["shape"]
    target_payload = repack_q8_0_split_rows(source_payload, rows, columns)
    manifest = build_q8_0_conversion_manifest(
        source_name=tensor_name,
        source_shape=(rows, columns),
        source_payload=source_payload,
        target_payload=target_payload,
    )

    source_reader = GGUF.__new__(GGUF)
    source_reader.f = io.BytesIO(source_payload)
    source_reader.tensors = {
        tensor_name: {
            "shape": (rows, columns),
            "type": GGML_Q8_0,
            "start": 0,
            "nbytes": len(source_payload),
        }
    }
    source_values = source_reader.read_f32(tensor_name).reshape(-1)

    codes_per_row = rows * columns
    scales_per_row = columns // 32 * 2
    output_values = np.empty(codes_per_row, dtype=np.float32)
    row_stride = columns + scales_per_row
    for row in range(rows):
        c0 = row * columns
        r0 = row * row_stride
        q = (
            np.frombuffer(target_payload[r0 : r0 + columns], dtype=np.int8)
            .astype(np.float32)
            .reshape(columns // 32, 32)
        )
        s0 = r0 + columns
        scales = np.frombuffer(target_payload[s0 : s0 + scales_per_row], dtype="<f2").astype(
            np.float32
        )
        output_values[c0 : c0 + columns] = (q * scales[:, None]).reshape(-1)
    if not np.array_equal(source_values, output_values):
        raise ValueError("split-row values differ from source GGML decoding")
    return {
        "tensor": tensor_name,
        "shape_rows_columns": [rows, columns],
        "source_payload_bytes": len(source_payload),
        "source_payload_sha256": hashlib.sha256(source_payload).hexdigest(),
        "target_payload_bytes": len(target_payload),
        "target_payload_sha256": hashlib.sha256(target_payload).hexdigest(),
        "source_decoded_f32_sha256": hashlib.sha256(
            source_values.astype("<f4").tobytes()
        ).hexdigest(),
        "target_decoded_f32_sha256": hashlib.sha256(
            output_values.astype("<f4").tobytes()
        ).hexdigest(),
        "decoded_values_bitwise_equal": True,
        "conversion_manifest": manifest,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("tensor_name")
    parser.add_argument("payload", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(
        json.loads(args.inventory.read_text()), args.tensor_name, args.payload.read_bytes()
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"PASS: {result['tensor']} repacked; {result['decoded_values_bitwise_equal']=}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
