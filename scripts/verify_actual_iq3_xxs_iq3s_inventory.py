#!/usr/bin/env python3
"""Stream pinned IQ3_XXS tensor ranges through Python and compiled C decoders."""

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
from gguf_iq3_xxs import BLOCK_BYTES, decode_iq3_xxs

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ORACLE = ROOT / "scripts/reference/iq3_xxs_upstream_oracle.c"
ARTIFACT_URL = "https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/f0da1097633dd7c2f5733e4077cff861be122245/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
ARTIFACT_FILE = "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
ARTIFACT_SIZE = 11425259648
ARTIFACT_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
EXPECTED = {
    "blk.8.ffn_gate_up_exps.weight",
    "blk.11.ffn_gate_up_exps.weight",
    "blk.13.ffn_gate_up_exps.weight",
    "blk.17.ffn_gate_up_exps.weight",
    "blk.20.ffn_gate_up_exps.weight",
    "blk.22.ffn_gate_up_exps.weight",
}
CHUNK_BLOCKS = 16384


def _read_exact(stream, n):
    parts = []
    while n:
        b = stream.read(n)
        if not b:
            raise ValueError(f"truncated tensor stream, missing {n} bytes")
        parts.append(b)
        n -= len(b)
    return b"".join(parts)


def verify_stream(tensor, stream, oracle, chunk_blocks=CHUNK_BLOCKS):
    if tensor.get("type_id") != 18 or tensor.get("type_name") != "IQ3_XXS":
        raise ValueError("tensor must be GGML IQ3_XXS type ID 18")
    shape = tuple(int(x) for x in tensor["shape"])
    elements = math.prod(shape)
    if elements % 256:
        raise ValueError("IQ3_XXS element count must be divisible by 256")
    blocks = elements // 256
    size = blocks * BLOCK_BYTES
    if tensor.get("byte_size") != size:
        raise ValueError("inventory byte size disagrees with IQ3_XXS block layout")
    if chunk_blocks <= 0:
        raise ValueError("chunk_blocks must be positive")
    payload_hash = hashlib.sha256()
    decoded_hash = hashlib.sha256()
    for first in range(0, blocks, chunk_blocks):
        count = min(chunk_blocks, blocks - first)
        raw = _read_exact(stream, count * BLOCK_BYTES)
        payload_hash.update(raw)
        py = decode_iq3_xxs(raw, (count * 256,))
        src = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        dst = (ctypes.c_float * (count * 256))()
        if oracle(src, count, dst):
            raise ValueError(f"C oracle rejected {tensor['name']} block {first}")
        cv = np.ctypeslib.as_array(dst)
        if not np.array_equal(py.view(np.uint32), cv.view(np.uint32)):
            raise ValueError(f"Python/C mismatch in {tensor['name']} block {first}")
        decoded_hash.update(py.astype("<f4", copy=False).tobytes())
    if stream.read(1):
        raise ValueError(f"range contains excess bytes for {tensor['name']}")
    return {
        "name": tensor["name"],
        "shape": list(shape),
        "type_id": 18,
        "offset": tensor["offset"],
        "payload_bytes": size,
        "blocks": blocks,
        "payload_sha256": payload_hash.hexdigest(),
        "decoded_f32_sha256": decoded_hash.hexdigest(),
        "python_c_bitwise_equal": True,
        "chunk_blocks": chunk_blocks,
    }


def _compile_oracle(source, directory):
    so = directory / "libiq3_xxs_oracle.so"
    subprocess.run(
        ["gcc", "-O2", "-std=c11", "-shared", "-fPIC", str(source), "-o", str(so)], check=True
    )
    fn = ctypes.CDLL(str(so)).ggml_iq3_xxs_dequantize_fixture
    fn.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_int64, ctypes.POINTER(ctypes.c_float)]
    fn.restype = ctypes.c_int
    return fn


def verify_inventory(
    inv,
    artifact_url=ARTIFACT_URL,
    oracle_source=DEFAULT_ORACLE,
    opener=urllib.request.urlopen,
    progress=print,
    chunk_blocks=CHUNK_BLOCKS,
):
    if (
        inv.get("file") != ARTIFACT_FILE
        or inv.get("file_size") != ARTIFACT_SIZE
        or inv.get("artifact_sha256_pinned_not_recomputed") != ARTIFACT_SHA256
    ):
        raise ValueError("inventory does not match pinned IQ3_XXS artifact")
    tensors = sorted(
        (t for t in inv.get("tensors", []) if t.get("type_id") == 18), key=lambda t: t["name"]
    )
    if {t["name"] for t in tensors} != EXPECTED or len(tensors) != 6:
        raise ValueError("pinned IQ3_XXS tensor inventory changed")
    if inv.get("data_offset") is None:
        raise ValueError("inventory missing GGUF data offset")
    out = []
    total = 0
    with tempfile.TemporaryDirectory(prefix="iq3-xxs-oracle-") as td:
        oracle = _compile_oracle(oracle_source, Path(td))
        for i, t in enumerate(tensors, 1):
            start = int(t["offset"])
            length = int(t["byte_size"])
            if start != int(inv["data_offset"]) + int(t["data_offset_relative"]):
                raise ValueError(f"absolute/relative offset mismatch: {t['name']}")
            end = start + length - 1
            req = urllib.request.Request(
                artifact_url,
                headers={
                    "Range": f"bytes={start}-{end}",
                    "User-Agent": "llm.asm-readonly-validation",
                },
            )
            with opener(req, timeout=180) as response:
                if response.status != 206:
                    raise ValueError(f"expected HTTP 206 for {t['name']}, got {response.status}")
                if response.headers.get("Content-Range") != f"bytes {start}-{end}/{ARTIFACT_SIZE}":
                    raise ValueError(f"unexpected Content-Range for {t['name']}")
                rec = verify_stream(t, response, oracle, chunk_blocks)
            out.append(rec)
            total += length
            progress(f"{i}/{len(tensors)} {t['name']} PASS ({length} bytes)")
    return {
        "artifact": ARTIFACT_FILE,
        "artifact_revision": "f0da1097633dd7c2f5733e4077cff861be122245",
        "artifact_file_size": ARTIFACT_SIZE,
        "artifact_sha256_pinned_not_recomputed": ARTIFACT_SHA256,
        "tensor_count": len(out),
        "total_payload_bytes": total,
        "all_python_c_bitwise_equal": True,
        "retrieval": "sequential immutable-revision HTTP ranges; tensor payloads not persisted",
        "chunk_blocks": chunk_blocks,
        "tensors": out,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inventory", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--chunk-blocks", type=int, default=CHUNK_BLOCKS)
    a = p.parse_args()
    result = verify_inventory(json.loads(a.inventory.read_text()), chunk_blocks=a.chunk_blocks)
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"PASS: {result['tensor_count']} tensors / {result['total_payload_bytes']} bytes")


if __name__ == "__main__":
    main()
