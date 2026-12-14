#!/usr/bin/env python3
"""Validate actual IQ3_XXS BF16 tensor reads against direct BF16 bit expansion."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import urllib.request
from pathlib import Path

import numpy as np
from gguf_q2_to_asmbin import GGML_BF16, GGUF

ROOT = Path(__file__).resolve().parents[1]
URL = "https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/f0da1097633dd7c2f5733e4077cff861be122245/Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf"
FILE = "Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf"
SIZE = 10608205952
SHA = "f6533d05a0f01d6187160a51dc43e136b39dcc69485c2b819fda7ade0f4611ea"
CHUNK_ELEMENTS = 65536


def verify_stream(t, stream, chunk_elements=CHUNK_ELEMENTS):
    if t.get("type_id") != GGML_BF16 or t.get("type_name") != "BF16":
        raise ValueError("tensor must be GGML BF16 type ID 30")
    shape = tuple(int(x) for x in t["shape"])
    n = math.prod(shape)
    if n * 2 != int(t["byte_size"]):
        raise ValueError("inventory byte size disagrees with BF16 layout")
    if chunk_elements <= 0:
        raise ValueError("chunk_elements must be positive")
    payload = hashlib.sha256()
    reader_hash = hashlib.sha256()
    oracle_hash = hashlib.sha256()
    for first in range(0, n, chunk_elements):
        count = min(chunk_elements, n - first)
        raw = stream.read(count * 2)
        if len(raw) != count * 2:
            raise ValueError(f"truncated BF16 stream at element {first}")
        payload.update(raw)
        reader = GGUF.__new__(GGUF)
        reader.f = io.BytesIO(raw)
        name = t["name"]
        reader.tensors = {
            name: {"shape": (count,), "type": GGML_BF16, "start": 0, "nbytes": len(raw)}
        }
        values = reader.read_f32(name).astype("<f4", copy=False)
        words = np.frombuffer(raw, dtype="<u2").astype("<u4") << 16
        reference = words.view("<f4")
        if not np.array_equal(values.view("<u4"), reference.view("<u4")):
            raise ValueError(f"BF16 direct expansion mismatch in {name} at element {first}")
        reader_hash.update(values.tobytes())
        oracle_hash.update(reference.tobytes())
    if stream.read(1):
        raise ValueError(f"range contains excess bytes for {t['name']}")
    return {
        "name": t["name"],
        "shape": list(shape),
        "type_id": 30,
        "offset": int(t["offset"]),
        "payload_bytes": n * 2,
        "payload_sha256": payload.hexdigest(),
        "reader_f32_sha256": reader_hash.hexdigest(),
        "direct_expansion_f32_sha256": oracle_hash.hexdigest(),
        "reader_matches_direct_expansion": True,
        "chunk_elements": chunk_elements,
    }


def verify_inventory(
    inv,
    artifact_url=URL,
    opener=urllib.request.urlopen,
    progress=print,
    chunk_elements=CHUNK_ELEMENTS,
):
    if (
        inv.get("file") != FILE
        or inv.get("file_size") != SIZE
        or inv.get("artifact_sha256_pinned_not_recomputed") != SHA
    ):
        raise ValueError("inventory does not match pinned IQ3_XXS artifact")
    tensors = sorted(
        (t for t in inv.get("tensors", []) if t.get("type_id") == 30), key=lambda t: t["name"]
    )
    if len(tensors) != 57:
        raise ValueError("expected 57 pinned BF16 tensors")
    result = []
    total = 0
    for i, t in enumerate(tensors, 1):
        start = int(t["offset"])
        size = int(t["byte_size"])
        if start != int(inv["data_offset"]) + int(t["data_offset_relative"]):
            raise ValueError(f"absolute/relative offset mismatch: {t['name']}")
        end = start + size - 1
        req = urllib.request.Request(
            artifact_url,
            headers={"Range": f"bytes={start}-{end}", "User-Agent": "llm.asm-readonly-validation"},
        )
        with opener(req, timeout=180) as response:
            if response.status != 206:
                raise ValueError(f"expected HTTP 206 for {t['name']}, got {response.status}")
            if response.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}":
                raise ValueError(f"unexpected Content-Range for {t['name']}")
            rec = verify_stream(t, response, chunk_elements)
        result.append(rec)
        total += size
        progress(f"{i}/{len(tensors)} {t['name']} PASS ({size} bytes)")
    return {
        "artifact": FILE,
        "artifact_revision": inv["revision"],
        "artifact_file_size": SIZE,
        "artifact_sha256_pinned_not_recomputed": SHA,
        "tensor_count": len(result),
        "total_payload_bytes": total,
        "all_reader_hashes_match_direct_expansion": True,
        "retrieval": "sequential immutable-revision HTTP ranges; tensor payloads not persisted",
        "chunk_elements": chunk_elements,
        "tensors": result,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inventory", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--chunk-elements", type=int, default=CHUNK_ELEMENTS)
    a = p.parse_args()
    value = verify_inventory(json.loads(a.inventory.read_text()), chunk_elements=a.chunk_elements)
    a.out.write_text(json.dumps(value, indent=2) + "\n")
    print(f"PASS: {value['tensor_count']} tensors / {value['total_payload_bytes']} bytes")


if __name__ == "__main__":
    main()
