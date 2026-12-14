#!/usr/bin/env python3
"""Stream pinned IQ4_XS ranges through GGUF.read_f32 and compare P1.91 hashes."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import urllib.request
from pathlib import Path

from gguf_q2_to_asmbin import GGML_IQ4_XS, GGUF

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_URL = "https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/f0da1097633dd7c2f5733e4077cff861be122245/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
ARTIFACT_FILE = "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
ARTIFACT_SIZE = 11425259648
ARTIFACT_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
EXPECTED = {
    "blk.4.attn_q.weight",
    "blk.7.attn_gate.weight",
    "blk.7.attn_k.weight",
    "blk.11.attn_k.weight",
    "blk.15.attn_q.weight",
    "blk.18.attn_q.weight",
    "blk.19.attn_gate.weight",
    "blk.20.attn_q.weight",
    "blk.21.attn_k.weight",
    "blk.21.attn_q.weight",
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


def verify_stream(t, stream, prior, chunk_blocks=CHUNK_BLOCKS):
    if t.get("type_id") != 23 or t.get("type_name") != "IQ4_XS":
        raise ValueError("tensor must be GGML IQ4_XS type ID 23")
    shape = tuple(int(x) for x in t["shape"])
    n = math.prod(shape)
    if n % 256:
        raise ValueError("IQ4_XS element count must be divisible by 256")
    blocks = n // 256
    size = blocks * 136
    if t.get("byte_size") != size:
        raise ValueError("inventory byte size disagrees with IQ4_XS block layout")
    if chunk_blocks <= 0:
        raise ValueError("chunk_blocks must be positive")
    old = prior.get(t["name"])
    if old is None:
        raise ValueError(f"P1.91 missing {t['name']}")
    ph = hashlib.sha256()
    dh = hashlib.sha256()
    for first in range(0, blocks, chunk_blocks):
        count = min(chunk_blocks, blocks - first)
        raw = _read_exact(stream, count * 136)
        ph.update(raw)
        r = GGUF.__new__(GGUF)
        r.f = io.BytesIO(raw)
        r.tensors = {
            t["name"]: {
                "shape": (count * 256,),
                "type": GGML_IQ4_XS,
                "start": 0,
                "nbytes": len(raw),
            }
        }
        values = r.read_f32(t["name"])
        dh.update(values.astype("<f4", copy=False).tobytes())
    if stream.read(1):
        raise ValueError(f"range contains excess bytes for {t['name']}")
    p = ph.hexdigest()
    d = dh.hexdigest()
    return {
        "name": t["name"],
        "shape": list(shape),
        "type_id": 23,
        "offset": t["offset"],
        "payload_bytes": size,
        "blocks": blocks,
        "payload_sha256": p,
        "reader_decoded_f32_sha256": d,
        "matches_p1_91_payload": p == old["payload_sha256"],
        "matches_p1_91_oracle_f32": d == old["decoded_f32_sha256"],
        "chunk_blocks": chunk_blocks,
    }


def verify_inventory(
    inv,
    prior,
    artifact_url=ARTIFACT_URL,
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
    if prior.get("artifact") != ARTIFACT_FILE or prior.get("artifact_revision") != inv.get(
        "revision"
    ):
        raise ValueError("P1.91 artifact identity mismatch")
    ts = sorted(
        (t for t in inv.get("tensors", []) if t.get("type_id") == 23), key=lambda x: x["name"]
    )
    if {t["name"] for t in ts} != EXPECTED or len(ts) != 10:
        raise ValueError("pinned IQ4_XS tensor inventory changed")
    old = {t["name"]: t for t in prior.get("tensors", [])}
    out = []
    total = 0
    for i, t in enumerate(ts, 1):
        start = int(t["offset"])
        length = int(t["byte_size"])
        if start != int(inv["data_offset"]) + int(t["data_offset_relative"]):
            raise ValueError(f"absolute/relative offset mismatch: {t['name']}")
        end = start + length - 1
        req = urllib.request.Request(
            artifact_url,
            headers={"Range": f"bytes={start}-{end}", "User-Agent": "llm.asm-readonly-validation"},
        )
        with opener(req, timeout=180) as r:
            if r.status != 206:
                raise ValueError(f"expected HTTP 206 for {t['name']}; got {r.status}")
            if r.headers.get("Content-Range") != f"bytes {start}-{end}/{ARTIFACT_SIZE}":
                raise ValueError(f"unexpected Content-Range for {t['name']}")
            rec = verify_stream(t, r, old, chunk_blocks)
        if not rec["matches_p1_91_payload"] or not rec["matches_p1_91_oracle_f32"]:
            raise ValueError(f"hash mismatch against P1.91 for {t['name']}")
        out.append(rec)
        total += length
        progress(f"{i}/{len(ts)} {t['name']} PASS ({length} bytes)")
    return {
        "artifact": ARTIFACT_FILE,
        "artifact_revision": inv["revision"],
        "artifact_file_size": ARTIFACT_SIZE,
        "artifact_sha256_pinned_not_recomputed": ARTIFACT_SHA256,
        "tensor_count": len(out),
        "total_payload_bytes": total,
        "all_reader_hashes_match_p1_91": True,
        "retrieval": "sequential immutable-revision HTTP ranges; tensor payloads not persisted",
        "chunk_blocks": chunk_blocks,
        "tensors": out,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inventory", type=Path)
    p.add_argument("p1_91", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--chunk-blocks", type=int, default=CHUNK_BLOCKS)
    a = p.parse_args()
    x = verify_inventory(
        json.loads(a.inventory.read_text()),
        json.loads(a.p1_91.read_text()),
        chunk_blocks=a.chunk_blocks,
    )
    a.out.write_text(json.dumps(x, indent=2) + "\n")
    print(f"PASS: {x['tensor_count']} tensors / {x['total_payload_bytes']} bytes")


if __name__ == "__main__":
    main()
