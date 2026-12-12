#!/usr/bin/env python3
"""Stream pinned IQ3_S tensor ranges through the decoder and compiled oracle."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import subprocess
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

from gguf_iq3_s import BLOCK_BYTES, decode_iq3_s

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ORACLE = ROOT / "scripts/reference/iq3_s_upstream_oracle.c"
CHUNK_BLOCKS = 16384
ARTIFACT_URL = (
    "https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/"
    "f0da1097633dd7c2f5733e4077cff861be122245/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
)
ARTIFACT_FILE = "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
ARTIFACT_SIZE = 11425259648
ARTIFACT_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
EXPECTED_TENSORS = {
    "blk.9.ffn_gate_up_exps.weight",
    "blk.10.ffn_gate_up_exps.weight",
    "blk.15.ffn_gate_up_exps.weight",
    "blk.21.ffn_gate_up_exps.weight",
}


def _read_exact(stream, count: int) -> bytes:
    parts = []
    remaining = count
    while remaining:
        data = stream.read(remaining)
        if not data:
            raise ValueError(f"truncated ranged tensor payload: missing {remaining} bytes")
        parts.append(data)
        remaining -= len(data)
    return b"".join(parts)


def verify_stream(tensor: dict, stream, oracle, chunk_blocks: int = CHUNK_BLOCKS) -> dict:
    if tensor.get("type_id") != 21 or tensor.get("type_name") != "IQ3_S":
        raise ValueError("tensor must be GGML IQ3_S type ID 21")
    shape = tuple(int(dim) for dim in tensor["shape"])
    elements = math.prod(shape)
    if elements % 256:
        raise ValueError("IQ3_S element count must be divisible by 256")
    blocks = elements // 256
    expected = blocks * BLOCK_BYTES
    if tensor.get("byte_size") != expected:
        raise ValueError("inventory byte size disagrees with IQ3_S block layout")
    if chunk_blocks <= 0:
        raise ValueError("chunk_blocks must be positive")

    payload_hash = hashlib.sha256()
    decoded_hash = hashlib.sha256()
    for first in range(0, blocks, chunk_blocks):
        count = min(chunk_blocks, blocks - first)
        raw = _read_exact(stream, count * BLOCK_BYTES)
        payload_hash.update(raw)
        python_values = decode_iq3_s(raw, (count * 256,))
        data = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        output = (ctypes.c_float * (count * 256))()
        if oracle(data, count, output) != 0:
            raise ValueError(f"C oracle rejected {tensor['name']} block {first}")
        c_values = np.ctypeslib.as_array(output)
        if not np.array_equal(python_values.view(np.uint32), c_values.view(np.uint32)):
            raise ValueError(f"Python/C mismatch: {tensor['name']} block {first}")
        decoded_hash.update(python_values.astype("<f4", copy=False).tobytes())
    if stream.read(1):
        raise ValueError(f"ranged response exceeds payload size for {tensor['name']}")
    return {
        "name": tensor["name"],
        "shape": list(shape),
        "type_id": 21,
        "offset": tensor["offset"],
        "payload_bytes": expected,
        "blocks": blocks,
        "payload_sha256": payload_hash.hexdigest(),
        "decoded_f32_sha256": decoded_hash.hexdigest(),
        "python_c_bitwise_equal": True,
        "chunk_blocks": chunk_blocks,
    }


def _compile_oracle(source: Path, directory: Path):
    library = directory / "libiq3_s_oracle.so"
    subprocess.run(
        ["gcc", "-O2", "-std=gnu11", "-shared", "-fPIC", str(source), "-o", str(library)],
        check=True,
    )
    oracle = ctypes.CDLL(str(library)).ggml_iq3_s_dequantize_fixture
    oracle.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_float),
    ]
    oracle.restype = ctypes.c_int
    return oracle


def verify_inventory(
    inventory: dict,
    artifact_url: str = ARTIFACT_URL,
    oracle_source: Path = DEFAULT_ORACLE,
    opener=urllib.request.urlopen,
    progress=print,
    chunk_blocks: int = CHUNK_BLOCKS,
) -> dict:
    if inventory.get("file") != ARTIFACT_FILE or inventory.get("file_size") != ARTIFACT_SIZE:
        raise ValueError("inventory does not match the pinned IQ3_S GGUF artifact")
    tensors = sorted(
        (t for t in inventory.get("tensors", []) if t.get("type_id") == 21), key=lambda t: t["name"]
    )
    names = {t["name"] for t in tensors}
    if names != EXPECTED_TENSORS or len(tensors) != 4:
        raise ValueError("pinned IQ3_S tensor inventory changed")
    if inventory.get("data_offset") is None:
        raise ValueError("inventory is missing GGUF data_offset")

    records = []
    total_bytes = 0
    with tempfile.TemporaryDirectory(prefix="iq3-s-inventory-oracle-") as temp:
        oracle = _compile_oracle(oracle_source, Path(temp))
        for index, tensor in enumerate(tensors, 1):
            start = int(tensor["offset"])
            length = int(tensor["byte_size"])
            if start != int(inventory["data_offset"]) + int(tensor["data_offset_relative"]):
                raise ValueError(f"absolute/relative tensor offset mismatch: {tensor['name']}")
            end = start + length - 1
            request = urllib.request.Request(
                artifact_url,
                headers={
                    "Range": f"bytes={start}-{end}",
                    "User-Agent": "llm.asm-readonly-validation",
                },
            )
            with opener(request, timeout=120) as response:
                if response.status != 206:
                    raise ValueError(
                        f"expected HTTP 206 for {tensor['name']}; received {response.status}"
                    )
                expected_range = f"bytes {start}-{end}/{ARTIFACT_SIZE}"
                if response.headers.get("Content-Range") != expected_range:
                    raise ValueError(f"unexpected Content-Range for {tensor['name']}")
                record = verify_stream(tensor, response, oracle, chunk_blocks)
            records.append(record)
            total_bytes += length
            progress(f"{index}/{len(tensors)} {tensor['name']} PASS ({length} bytes)")
    return {
        "artifact": ARTIFACT_FILE,
        "artifact_revision": "f0da1097633dd7c2f5733e4077cff861be122245",
        "artifact_file_size": ARTIFACT_SIZE,
        "artifact_sha256_pinned_not_recomputed": ARTIFACT_SHA256,
        "tensor_count": len(records),
        "total_payload_bytes": total_bytes,
        "all_python_c_bitwise_equal": True,
        "retrieval": "sequential immutable-revision HTTP range requests; payloads not persisted",
        "chunk_blocks": chunk_blocks,
        "tensors": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("--url", default=ARTIFACT_URL)
    parser.add_argument("--oracle", type=Path, default=DEFAULT_ORACLE)
    parser.add_argument("--chunk-blocks", type=int, default=CHUNK_BLOCKS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify_inventory(
        json.loads(args.inventory.read_text()),
        args.url,
        args.oracle,
        chunk_blocks=args.chunk_blocks,
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS: {result['tensor_count']} IQ3_S tensors / {result['total_payload_bytes']} bytes; all blocks match"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
