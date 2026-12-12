#!/usr/bin/env python3
"""Verify all Q8_0 tensors in a concatenated extraction against C oracle."""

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


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ORACLE = ROOT / "scripts/reference/q8_0_upstream_oracle.c"


def verify_inventory(
    inventory: dict, payload_bundle: bytes, oracle_source: Path = DEFAULT_ORACLE
) -> dict:
    tensors = [item for item in inventory["tensors"] if item.get("type_id") == GGML_Q8_0]
    if not tensors:
        raise ValueError("inventory has no Q8_0 tensors")
    records = []
    cursor = 0
    with tempfile.TemporaryDirectory(prefix="all-q8-oracle-") as temp:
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
        for tensor in tensors:
            elements = int(np.prod(tensor["shape"]))
            if elements % 32:
                raise ValueError(f"{tensor['name']}: element count is not block aligned")
            payload_len = elements // 32 * 34
            payload = payload_bundle[cursor : cursor + payload_len]
            if len(payload) != payload_len:
                raise ValueError(f"{tensor['name']}: truncated payload bundle")
            cursor += payload_len
            reader = GGUF.__new__(GGUF)
            reader.f = io.BytesIO(payload)
            reader.tensors = {
                tensor["name"]: {
                    "shape": tuple(tensor["shape"]),
                    "type": GGML_Q8_0,
                    "start": 0,
                    "nbytes": tensor["byte_size"],
                }
            }
            decoded = reader.read_f32(tensor["name"]).astype("<f4", copy=False).reshape(-1)
            raw = (ctypes.c_uint8 * payload_len).from_buffer_copy(payload)
            output = (ctypes.c_float * elements)()
            if oracle(raw, elements // 32, output) != 0:
                raise ValueError(f"{tensor['name']}: C oracle rejected payload")
            reference = np.ctypeslib.as_array(output)
            if not np.array_equal(decoded, reference):
                raise ValueError(f"{tensor['name']}: Python/C decoded values differ")
            records.append(
                {
                    "name": tensor["name"],
                    "shape": tensor["shape"],
                    "offset": tensor["offset"],
                    "payload_bytes": payload_len,
                    "blocks": elements // 32,
                    "payload_sha256": hashlib.sha256(payload).hexdigest(),
                    "decoded_f32_sha256": hashlib.sha256(decoded.tobytes()).hexdigest(),
                    "python_c_bitwise_equal": True,
                }
            )
    if cursor != len(payload_bundle):
        raise ValueError("payload bundle has unreferenced trailing bytes")
    return {
        "architecture": inventory["architecture"],
        "q8_tensor_count": len(records),
        "total_payload_bytes": cursor,
        "payload_bundle_sha256": hashlib.sha256(payload_bundle).hexdigest(),
        "oracle": "compiled transcription of pinned ggml block_q8_0/dequantize_row_q8_0",
        "all_python_c_equal": True,
        "tensors": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("payload_bundle", type=Path)
    parser.add_argument("--oracle", type=Path, default=DEFAULT_ORACLE)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify_inventory(
        json.loads(args.inventory.read_text()), args.payload_bundle.read_bytes(), args.oracle
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS: {result['q8_tensor_count']} Q8_0 tensors, "
        f"{result['total_payload_bytes']} bytes; all decoded values bitwise equal"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
