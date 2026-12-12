#!/usr/bin/env python3
"""Compare one IQ4_NL tensor payload to a compiled source-formula C oracle in chunks."""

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

from gguf_iq4_nl import BLOCK_BYTES, decode_iq4_nl

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ORACLE = ROOT / "scripts/reference/iq4_nl_upstream_oracle.c"
CHUNK_BLOCKS = (4 * 1024 * 1024) // BLOCK_BYTES


def verify_tensor_payload(
    tensor: dict, payload: bytes, oracle_source: Path = DEFAULT_ORACLE
) -> dict:
    if tensor.get("type_id") != 20 or tensor.get("type_name") != "IQ4_NL":
        raise ValueError("tensor must be GGML IQ4_NL type ID 20")
    shape = tuple(int(dim) for dim in tensor["shape"])
    elements = math.prod(shape)
    if elements % 32:
        raise ValueError("IQ4_NL element count must be divisible by 32")
    expected_bytes = (elements // 32) * BLOCK_BYTES
    if tensor.get("byte_size") != expected_bytes or len(payload) != expected_bytes:
        raise ValueError(
            f"tensor payload length mismatch: expected {expected_bytes}, got {len(payload)}"
        )

    with tempfile.TemporaryDirectory(prefix="actual-iq4-nl-oracle-") as temp:
        library = Path(temp) / "libiq4_nl_oracle.so"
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
        oracle = ctypes.CDLL(str(library)).ggml_iq4_nl_dequantize_fixture
        oracle.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]
        oracle.restype = ctypes.c_int

        source_hash = hashlib.sha256()
        python_hash = hashlib.sha256()
        c_hash = hashlib.sha256()
        for start_block in range(0, elements // 32, CHUNK_BLOCKS):
            nblocks = min(CHUNK_BLOCKS, elements // 32 - start_block)
            start = start_block * BLOCK_BYTES
            end = start + nblocks * BLOCK_BYTES
            chunk = payload[start:end]
            source_hash.update(chunk)
            python_values = decode_iq4_nl(chunk, (nblocks * 32,))
            data = (ctypes.c_uint8 * len(chunk)).from_buffer_copy(chunk)
            output = (ctypes.c_float * (nblocks * 32))()
            if oracle(data, nblocks, output) != 0:
                raise ValueError(f"C oracle rejected chunk at block {start_block}")
            c_values = np.ctypeslib.as_array(output)
            if not np.array_equal(python_values.view(np.uint32), c_values.view(np.uint32)):
                raise ValueError(f"Python/C mismatch at block {start_block}")
            python_hash.update(python_values.tobytes())
            c_hash.update(c_values.tobytes())

    if python_hash.digest() != c_hash.digest():
        raise ValueError("decoded stream hashes differ")
    return {
        "name": tensor["name"],
        "shape": list(shape),
        "type_id": tensor["type_id"],
        "type_name": tensor["type_name"],
        "offset": tensor["offset"],
        "payload_bytes": len(payload),
        "blocks": elements // 32,
        "payload_sha256": source_hash.hexdigest(),
        "decoded_f32_sha256": python_hash.hexdigest(),
        "python_c_bitwise_equal": True,
        "chunk_blocks": CHUNK_BLOCKS,
        "oracle": "compiled transcription of pinned ggml IQ4_NL block decoder",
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
        f"PASS: {result['name']} {result['payload_bytes']} bytes; "
        f"{result['blocks']} blocks bitwise equal Python/C"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
