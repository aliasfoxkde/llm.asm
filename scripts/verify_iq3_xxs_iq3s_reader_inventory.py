#!/usr/bin/env python3
"""Stream pinned IQ3_XXS ranges through GGUF.read_f32 and compare P1.99 hashes."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import urllib.request
from pathlib import Path

from gguf_q2_to_asmbin import GGML_IQ3_XXS, GGUF

ROOT = Path(__file__).resolve().parents[1]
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


def verify_stream(tensor, stream, p1_99, chunk_blocks=CHUNK_BLOCKS):
    if tensor.get("type_id") != 18 or tensor.get("type_name") != "IQ3_XXS":
        raise ValueError("tensor must be GGML IQ3_XXS type ID 18")
    shape = tuple(int(x) for x in tensor["shape"])
    elements = math.prod(shape)
    if elements % 256:
        raise ValueError("IQ3_XXS element count must be divisible by 256")
    blocks = elements // 256
    block_bytes = 98
    expected = blocks * block_bytes
    if tensor.get("byte_size") != expected:
        raise ValueError("inventory byte size disagrees with IQ3_XXS block layout")
    if chunk_blocks <= 0:
        raise ValueError("chunk_blocks must be positive")
    expected_prior = p1_99.get(tensor["name"])
    if expected_prior is None:
        raise ValueError(f"P1.99 has no oracle record for {tensor['name']}")
    payload_hash = hashlib.sha256()
    decoded_hash = hashlib.sha256()
    for first in range(0, blocks, chunk_blocks):
        count = min(chunk_blocks, blocks - first)
        raw = _read_exact(stream, count * block_bytes)
        payload_hash.update(raw)
        reader = GGUF.__new__(GGUF)
        reader.f = io.BytesIO(raw)
        reader.tensors = {
            tensor["name"]: {
                "shape": (count * 256,),
                "type": GGML_IQ3_XXS,
                "start": 0,
                "nbytes": len(raw),
            }
        }
        values = reader.read_f32(tensor["name"])
        decoded_hash.update(values.astype("<f4", copy=False).tobytes())
    if stream.read(1):
        raise ValueError(f"range contains excess bytes for {tensor['name']}")
    payload = payload_hash.hexdigest()
    decoded = decoded_hash.hexdigest()
    return {
        "name": tensor["name"],
        "shape": list(shape),
        "type_id": 18,
        "offset": tensor["offset"],
        "payload_bytes": expected,
        "blocks": blocks,
        "payload_sha256": payload,
        "reader_decoded_f32_sha256": decoded,
        "matches_p1_99_payload": payload == expected_prior["payload_sha256"],
        "matches_p1_99_oracle_f32": decoded == expected_prior["decoded_f32_sha256"],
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
        raise ValueError("inventory does not match pinned IQ3_XXS artifact")
    if prior.get("artifact") != ARTIFACT_FILE or prior.get("artifact_revision") != inv.get(
        "revision"
    ):
        raise ValueError("P1.99 oracle manifest artifact identity mismatch")
    tensors = sorted(
        (t for t in inv.get("tensors", []) if t.get("type_id") == 18), key=lambda t: t["name"]
    )
    if {t["name"] for t in tensors} != EXPECTED or len(tensors) != 6:
        raise ValueError("pinned IQ3_XXS tensor inventory changed")
    prior_records = {t["name"]: t for t in prior.get("tensors", [])}
    out = []
    total = 0
    for i, t in enumerate(tensors, 1):
        start = int(t["offset"])
        length = int(t["byte_size"])
        if start != int(inv["data_offset"]) + int(t["data_offset_relative"]):
            raise ValueError(f"absolute/relative offset mismatch: {t['name']}")
        end = start + length - 1
        req = urllib.request.Request(
            artifact_url,
            headers={"Range": f"bytes={start}-{end}", "User-Agent": "llm.asm-readonly-validation"},
        )
        with opener(req, timeout=180) as response:
            if response.status != 206:
                raise ValueError(f"expected HTTP 206 for {t['name']}, got {response.status}")
            if response.headers.get("Content-Range") != f"bytes {start}-{end}/{ARTIFACT_SIZE}":
                raise ValueError(f"unexpected Content-Range for {t['name']}")
            rec = verify_stream(t, response, prior_records, chunk_blocks)
        if not rec["matches_p1_99_payload"] or not rec["matches_p1_99_oracle_f32"]:
            raise ValueError(f"hash mismatch against P1.99 for {t['name']}")
        out.append(rec)
        total += length
        progress(f"{i}/{len(tensors)} {t['name']} PASS ({length} bytes)")
    return {
        "artifact": ARTIFACT_FILE,
        "artifact_revision": inv["revision"],
        "artifact_file_size": ARTIFACT_SIZE,
        "artifact_sha256_pinned_not_recomputed": ARTIFACT_SHA256,
        "tensor_count": len(out),
        "total_payload_bytes": total,
        "all_reader_hashes_match_p1_99": True,
        "retrieval": "sequential immutable-revision HTTP ranges; tensor payloads not persisted",
        "chunk_blocks": chunk_blocks,
        "tensors": out,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inventory", type=Path)
    p.add_argument("p1_99", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--chunk-blocks", type=int, default=CHUNK_BLOCKS)
    a = p.parse_args()
    out = verify_inventory(
        json.loads(a.inventory.read_text()),
        json.loads(a.p1_99.read_text()),
        chunk_blocks=a.chunk_blocks,
    )
    a.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"PASS: {out['tensor_count']} tensors / {out['total_payload_bytes']} bytes")


if __name__ == "__main__":
    main()
