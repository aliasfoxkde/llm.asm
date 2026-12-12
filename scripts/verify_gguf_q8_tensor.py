#!/usr/bin/env python3
"""Compare one extracted GGUF Q8_0 tensor with the compiled C oracle."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import io
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from gguf_q2_to_asmbin import GGML_Q8_0, GGUF


def verify(inventory: dict, tensor_name: str, payload: bytes, oracle_source: Path) -> dict:
    tensor = next((item for item in inventory["tensors"] if item["name"] == tensor_name), None)
    if tensor is None or tensor.get("type_id") != GGML_Q8_0:
        raise ValueError("tensor is missing or is not GGML Q8_0")
    expected_len = tensor["byte_size"]
    if len(payload) != expected_len:
        raise ValueError("payload size differs from the metadata descriptor")
    n = int(np.prod(tensor["shape"]))
    if n % 32 or len(payload) != (n // 32) * 34:
        raise ValueError("payload does not match exact Q8_0 blocks")

    reader = GGUF.__new__(GGUF)
    reader.f = io.BytesIO(payload)
    reader.tensors = {
        tensor_name: {
            "shape": tuple(tensor["shape"]),
            "type": GGML_Q8_0,
            "start": 0,
            "nbytes": len(payload),
        }
    }
    decoded = reader.read_f32(tensor_name).astype("<f4", copy=False).reshape(-1)

    with tempfile.TemporaryDirectory(prefix="q8-real-oracle-") as temp:
        library = Path(temp) / "libq8_oracle.so"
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
        oracle = ctypes.CDLL(str(library)).ggml_q8_0_dequantize_fixture
        oracle.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]
        oracle.restype = ctypes.c_int
        source = (ctypes.c_uint8 * len(payload)).from_buffer_copy(payload)
        output = (ctypes.c_float * n)()
        if oracle(source, n // 32, output) != 0:
            raise ValueError("C oracle rejected the tensor payload")
        oracle_values = np.ctypeslib.as_array(output)
    if not np.array_equal(decoded, oracle_values):
        raise ValueError("Python decoder differs from compiled C oracle")
    return {
        "tensor": tensor_name,
        "shape": tensor["shape"],
        "type_id": tensor["type_id"],
        "payload_bytes": len(payload),
        "q8_blocks": n // 32,
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "decoded_values": n,
        "decoded_f32_sha256": hashlib.sha256(decoded.tobytes()).hexdigest(),
        "oracle_f32_sha256": hashlib.sha256(oracle_values.astype("<f4").tobytes()).hexdigest(),
        "python_c_bitwise_equal": True,
        "min": float(decoded.min()),
        "max": float(decoded.max()),
        "mean": float(decoded.mean(dtype=np.float64)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("tensor_name")
    parser.add_argument("payload", type=Path)
    parser.add_argument(
        "--oracle", type=Path, default=Path("scripts/reference/q8_0_upstream_oracle.c")
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(
        json.loads(args.inventory.read_text()),
        args.tensor_name,
        args.payload.read_bytes(),
        args.oracle,
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS: {result['tensor']} decoded {result['decoded_values']} values; Python/C bitwise equal"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
