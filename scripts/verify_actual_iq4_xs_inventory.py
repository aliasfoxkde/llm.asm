#!/usr/bin/env python3
"""Stream pinned IQ4_XS tensor ranges through Python and compiled C decoders."""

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
from gguf_iq4_xs import BLOCK_BYTES, decode_iq4_xs

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ORACLE = ROOT / "scripts/reference/iq4_xs_upstream_oracle.c"
ARTIFACT_URL = "https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/f0da1097633dd7c2f5733e4077cff861be122245/Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf"
ARTIFACT_FILE = "Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf"
ARTIFACT_SIZE = 10608205952
ARTIFACT_SHA256 = "f6533d05a0f01d6187160a51dc43e136b39dcc69485c2b819fda7ade0f4611ea"
EXPECTED = {
    "blk.0.attn_gate.weight",
    "blk.0.attn_k.weight",
    "blk.0.attn_q.weight",
    "blk.1.attn_gate.weight",
    "blk.1.attn_q.weight",
    "blk.10.attn_output.weight",
    "blk.11.attn_k.weight",
    "blk.13.attn_gate.weight",
    "blk.13.attn_q.weight",
    "blk.15.attn_gate.weight",
    "blk.16.attn_q.weight",
    "blk.17.attn_gate.weight",
    "blk.17.attn_k.weight",
    "blk.18.attn_q.weight",
    "blk.19.attn_gate.weight",
    "blk.19.attn_k.weight",
    "blk.19.attn_output.weight",
    "blk.19.attn_q.weight",
    "blk.2.attn_k.weight",
    "blk.2.attn_q.weight",
    "blk.20.attn_q.weight",
    "blk.21.attn_k.weight",
    "blk.21.attn_q.weight",
    "blk.22.attn_k.weight",
    "blk.22.attn_q.weight",
    "blk.3.attn_k.weight",
    "blk.3.attn_output.weight",
    "blk.3.attn_q.weight",
    "blk.4.attn_k.weight",
    "blk.4.attn_q.weight",
    "blk.5.attn_gate.weight",
    "blk.5.attn_output.weight",
    "blk.7.attn_q.weight",
    "blk.8.attn_gate.weight",
    "blk.8.attn_q.weight",
    "blk.9.attn_gate.weight",
    "blk.9.attn_q.weight",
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
    if t.get("type_id") != 23 or t.get("type_name") != "IQ4_XS":
        raise ValueError("tensor must be GGML IQ4_XS type ID 23")
    shape = tuple(int(x) for x in t["shape"])
    n = math.prod(shape)
    if n % 256:
        raise ValueError("IQ4_XS element count must be divisible by 256")
    blocks = n // 256
    size = blocks * BLOCK_BYTES
    if t.get("byte_size") != size:
        raise ValueError("inventory byte size disagrees with IQ4_XS block layout")
    if chunk_blocks <= 0:
        raise ValueError("chunk_blocks must be positive")
    ph = hashlib.sha256()
    dh = hashlib.sha256()
    for first in range(0, blocks, chunk_blocks):
        count = min(chunk_blocks, blocks - first)
        raw = _read_exact(stream, count * BLOCK_BYTES)
        ph.update(raw)
        py = decode_iq4_xs(raw, (count * 256,))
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
        "type_id": 23,
        "offset": t["offset"],
        "payload_bytes": size,
        "blocks": blocks,
        "payload_sha256": ph.hexdigest(),
        "decoded_f32_sha256": dh.hexdigest(),
        "python_c_bitwise_equal": True,
        "chunk_blocks": chunk_blocks,
    }


def _compile(src, td):
    so = td / "libiq4_xs_oracle.so"
    subprocess.run(
        ["gcc", "-O2", "-std=c11", "-shared", "-fPIC", str(src), "-o", str(so)], check=True
    )
    f = ctypes.CDLL(str(so)).ggml_iq4_xs_dequantize_fixture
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
        raise ValueError("inventory does not match pinned IQ4_XS artifact")
    ts = sorted(
        (t for t in inv.get("tensors", []) if t.get("type_id") == 23), key=lambda x: x["name"]
    )
    if {t["name"] for t in ts} != EXPECTED or len(ts) != 37:
        raise ValueError("pinned IQ4_XS tensor inventory changed")
    out = []
    total = 0
    with tempfile.TemporaryDirectory(prefix="iq4-xs-oracle-") as tmp:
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
