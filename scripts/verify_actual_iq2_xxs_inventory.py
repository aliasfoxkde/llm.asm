#!/usr/bin/env python3
"""Stream pinned IQ2_XXS tensor ranges through Python and compiled C decoders."""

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
from gguf_iq2_xxs import BLOCK_BYTES, decode_iq2_xxs

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ORACLE = ROOT / "scripts/reference/iq2_xxs_upstream_oracle.c"
ARTIFACT_URL = "https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/f0da1097633dd7c2f5733e4077cff861be122245/Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf"
ARTIFACT_FILE = "Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf"
ARTIFACT_SIZE = 10608205952
ARTIFACT_SHA256 = "f6533d05a0f01d6187160a51dc43e136b39dcc69485c2b819fda7ade0f4611ea"
EXPECTED = {
    "blk.13.ffn_gate_up_exps.weight",
    "blk.18.ffn_gate_up_exps.weight",
    "blk.3.ffn_gate_up_exps.weight",
    "blk.4.ffn_gate_up_exps.weight",
    "blk.5.ffn_gate_up_exps.weight",
    "blk.6.ffn_gate_up_exps.weight",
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


def verify_stream(t, stream, oracle, chunk_blocks=CHUNK_BLOCKS):
    if t.get("type_id") != 16 or t.get("type_name") != "IQ2_XXS":
        raise ValueError("tensor must be GGML IQ2_XXS type ID 16")
    shape = tuple(int(x) for x in t["shape"])
    n = math.prod(shape)
    if n % 256:
        raise ValueError("IQ2_XXS element count must be divisible by 256")
    blocks = n // 256
    size = blocks * BLOCK_BYTES
    if t.get("byte_size") != size:
        raise ValueError("inventory byte size disagrees with IQ2_XXS block layout")
    if chunk_blocks <= 0:
        raise ValueError("chunk_blocks must be positive")
    ph = hashlib.sha256()
    dh = hashlib.sha256()
    for first in range(0, blocks, chunk_blocks):
        count = min(chunk_blocks, blocks - first)
        raw = _read_exact(stream, count * BLOCK_BYTES)
        ph.update(raw)
        py = decode_iq2_xxs(raw, (count * 256,))
        src = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        dst = (ctypes.c_float * (count * 256))()
        if oracle(src, count, dst):
            raise ValueError(f"C oracle rejected {t['name']} block {first}")
        cv = np.ctypeslib.as_array(dst)
        if not np.array_equal(py.view(np.uint32), cv.view(np.uint32)):
            raise ValueError(f"Python/C mismatch at {t['name']} block {first}")
        dh.update(py.astype("<f4", copy=False).tobytes())
    if stream.read(1):
        raise ValueError(f"range contains excess bytes for {t['name']}")
    return {
        "name": t["name"],
        "shape": list(shape),
        "type_id": 16,
        "offset": t["offset"],
        "payload_bytes": size,
        "blocks": blocks,
        "payload_sha256": ph.hexdigest(),
        "decoded_f32_sha256": dh.hexdigest(),
        "python_c_bitwise_equal": True,
        "chunk_blocks": chunk_blocks,
    }


def _compile(src, td):
    so = td / "libiq2_xxs_oracle.so"
    subprocess.run(
        ["gcc", "-O2", "-std=c11", "-shared", "-fPIC", str(src), "-o", str(so)], check=True
    )
    f = ctypes.CDLL(str(so)).ggml_iq2_xxs_dequantize_fixture
    f.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_int64, ctypes.POINTER(ctypes.c_float)]
    f.restype = ctypes.c_int
    return f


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
        raise ValueError("inventory does not match pinned IQ2_XXS artifact")
    ts = sorted(
        (t for t in inv.get("tensors", []) if t.get("type_id") == 16), key=lambda x: x["name"]
    )
    if {t["name"] for t in ts} != EXPECTED or len(ts) != 6:
        raise ValueError("pinned IQ2_XXS tensor inventory changed")
    out = []
    total = 0
    with tempfile.TemporaryDirectory(prefix="iq2-xxs-oracle-") as tmp:
        oracle = _compile(oracle_source, Path(tmp))
        for i, t in enumerate(ts, 1):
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
            with opener(req, timeout=180) as r:
                if r.status != 206:
                    raise ValueError(f"expected HTTP 206 for {t['name']}; got {r.status}")
                if r.headers.get("Content-Range") != f"bytes {start}-{end}/{ARTIFACT_SIZE}":
                    raise ValueError(f"unexpected Content-Range for {t['name']}")
                rec = verify_stream(t, r, oracle, chunk_blocks)
            out.append(rec)
            total += length
            progress(f"{i}/{len(ts)} {t['name']} PASS ({length} bytes)")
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
    x = verify_inventory(json.loads(a.inventory.read_text()), chunk_blocks=a.chunk_blocks)
    a.out.write_text(json.dumps(x, indent=2) + "\n")
    print(f"PASS: {x['tensor_count']} tensors / {x['total_payload_bytes']} bytes")


if __name__ == "__main__":
    main()
