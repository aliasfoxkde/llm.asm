#!/usr/bin/env python3
"""Compare one Q4_K tensor payload to a compiled source-formula C oracle in chunks."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from gguf_q4_k import BLOCK_BYTES, decode_q4_k

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ORACLE = ROOT / "scripts/reference/q4_k_upstream_oracle.c"
CHUNK_BLOCKS = (3 * 1024 * 1024) // BLOCK_BYTES


def verify_tensor_payload(
    tensor: dict, payload: bytes, oracle_source: Path = DEFAULT_ORACLE
) -> dict:
    if tensor.get("type_id") != 12 or tensor.get("type_name") != "Q4_K":
        raise ValueError("tensor must be GGML Q4_K type ID 12")
    shape = tuple(int(dim) for dim in tensor["shape"])
    elements = math.prod(shape)
    if elements % 256:
        raise ValueError("Q4_K element count must be divisible by 256")
    expected = (elements // 256) * BLOCK_BYTES
    if tensor.get("byte_size") != expected or len(payload) != expected:
        raise ValueError(f"tensor payload length mismatch: expected {expected}, got {len(payload)}")

    with tempfile.TemporaryDirectory(prefix="actual-q4-k-oracle-") as temp:
        library = Path(temp) / "libq4_k_oracle.so"
        subprocess.run(
            [
                "gcc",
                "-O2",
                "-std=gnu11",
                "-shared",
                "-fPIC",
                str(oracle_source),
                "-o",
                str(library),
            ],
            check=True,
        )
        oracle = ctypes.CDLL(str(library)).ggml_q4_k_dequantize_fixture
        oracle.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]
        oracle.restype = ctypes.c_int
        payload_hash = hashlib.sha256()
        decoded_hash = hashlib.sha256()
        total_blocks = elements // 256
        for first in range(0, total_blocks, CHUNK_BLOCKS):
            count = min(CHUNK_BLOCKS, total_blocks - first)
            start = first * BLOCK_BYTES
            raw = payload[start : start + count * BLOCK_BYTES]
            payload_hash.update(raw)
            python_values = decode_q4_k(raw, (count * 256,))
            data = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
            output = (ctypes.c_float * (count * 256))()
            if oracle(data, count, output) != 0:
                raise ValueError(f"C oracle rejected block {first}")
            c_values = np.ctypeslib.as_array(output)
            if not np.array_equal(python_values.view(np.uint32), c_values.view(np.uint32)):
                raise ValueError(f"Python/C mismatch at block {first}")
            decoded_hash.update(python_values.tobytes())
    return {
        "name": tensor["name"],
        "shape": list(shape),
        "type_id": 12,
        "type_name": "Q4_K",
        "offset": tensor["offset"],
        "payload_bytes": expected,
        "blocks": elements // 256,
        "payload_sha256": payload_hash.hexdigest(),
        "decoded_f32_sha256": decoded_hash.hexdigest(),
        "python_c_bitwise_equal": True,
        "chunk_blocks": CHUNK_BLOCKS,
        "oracle": "compiled transcription of pinned ggml Q4_K block decoder",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("payload", type=Path)
    parser.add_argument("tensor_name")
    parser.add_argument("--oracle", type=Path, default=DEFAULT_ORACLE)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    inventory = json.loads(args.inventory.read_text())
    tensor = next((item for item in inventory["tensors"] if item["name"] == args.tensor_name), None)
    if tensor is None:
        raise SystemExit(f"tensor not found in inventory: {args.tensor_name}")
    result = verify_tensor_payload(tensor, args.payload.read_bytes(), args.oracle)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS: {result['name']} {result['payload_bytes']} bytes; {result['blocks']} blocks match"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
