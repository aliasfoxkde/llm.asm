#!/usr/bin/env python3
"""Validate IQ3_XXS IQ4_NL payloads through GGUF.read_f32 against P1.110 hashes."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import time
from pathlib import Path

import requests
from gguf_iq4_nl import BLOCK_BYTES
from gguf_q2_to_asmbin import GGML_IQ4_NL, GGUF

URL = "https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/f0da1097633dd7c2f5733e4077cff861be122245/Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf"
FILE = "Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf"
REV = "f0da1097633dd7c2f5733e4077cff861be122245"
SIZE = 10608205952
SHA = "f6533d05a0f01d6187160a51dc43e136b39dcc69485c2b819fda7ade0f4611ea"
CHUNK_BLOCKS = 65536


def read_exact(stream, n):
    b = bytearray()
    while len(b) < n:
        x = stream.read(n - len(b))
        if not x:
            raise ValueError(f"truncated IQ4_NL range: missing {n - len(b)} bytes")
        b.extend(x)
    return bytes(b)


def verify_stream(t, stream, expected, chunk_blocks=CHUNK_BLOCKS):
    if t.get("type_id") != GGML_IQ4_NL or t.get("type_name") != "IQ4_NL":
        raise ValueError("tensor must be GGML IQ4_NL type ID 20")
    shape = tuple(int(x) for x in t["shape"])
    n = math.prod(shape)
    if n % 32 or n // 32 * BLOCK_BYTES != int(t["byte_size"]):
        raise ValueError("inventory byte size disagrees with IQ4_NL layout")
    if chunk_blocks <= 0:
        raise ValueError("chunk_blocks must be positive")
    payload = hashlib.sha256()
    reader = hashlib.sha256()
    blocks = n // 32
    for first in range(0, blocks, chunk_blocks):
        count = min(chunk_blocks, blocks - first)
        raw = read_exact(stream, count * BLOCK_BYTES)
        payload.update(raw)
        name = t["name"]
        r = GGUF.__new__(GGUF)
        r.f = io.BytesIO(raw)
        r.tensors = {
            name: {"shape": (count * 32,), "type": GGML_IQ4_NL, "start": 0, "nbytes": len(raw)}
        }
        reader.update(r.read_f32(name).astype("<f4", copy=False).tobytes())
    if stream.read(1):
        raise ValueError(f"range contains excess bytes for {t['name']}")
    rh = reader.hexdigest()
    if rh != expected["decoded_f32_sha256"]:
        raise ValueError(f"generic-reader hash mismatch for {t['name']}")
    if payload.hexdigest() != expected["payload_sha256"]:
        raise ValueError(f"payload hash mismatch for {t['name']}")
    return {
        "name": t["name"],
        "shape": list(shape),
        "type_id": 20,
        "offset": int(t["offset"]),
        "payload_bytes": int(t["byte_size"]),
        "payload_sha256": payload.hexdigest(),
        "reader_f32_sha256": rh,
        "standalone_decoded_f32_sha256": expected["decoded_f32_sha256"],
        "reader_matches_standalone_and_payload": True,
        "chunk_blocks": chunk_blocks,
    }


def verify_inventory(inv, standalone, artifact_url=URL, progress=print, partial_path=None):
    if (
        inv.get("file") != FILE
        or inv.get("revision") != REV
        or inv.get("file_size") != SIZE
        or inv.get("artifact_sha256_pinned_not_recomputed") != SHA
    ):
        raise ValueError("inventory does not match pinned IQ3_XXS artifact")
    if (
        standalone.get("artifact") != FILE
        or standalone.get("artifact_revision") != REV
        or not standalone.get("all_python_c_bitwise_equal")
    ):
        raise ValueError("standalone evidence does not match pinned IQ3_XXS IQ4_NL validation")
    expected = {x["name"]: x for x in standalone["tensors"]}
    ts = sorted((t for t in inv["tensors"] if t.get("type_id") == 20), key=lambda t: t["name"])
    if len(ts) != 18 or set(expected) != {t["name"] for t in ts}:
        raise ValueError("expected exact 18-tensor IQ4_NL inventory/evidence match")
    done = {}
    if partial_path and Path(partial_path).exists():
        p = json.loads(Path(partial_path).read_text())
        if p.get("artifact") != FILE or p.get("artifact_revision") != REV:
            raise ValueError("partial evidence identity mismatch")
        done = {x["name"]: x for x in p.get("tensors", [])}
    session = requests.Session()
    out = []
    total = 0
    try:
        for i, t in enumerate(ts, 1):
            start = int(t["offset"])
            size = int(t["byte_size"])
            if start != int(inv["data_offset"]) + int(t["data_offset_relative"]):
                raise ValueError(f"absolute/relative offset mismatch: {t['name']}")
            if t["name"] in done:
                rec = done[t["name"]]
                if rec.get("reader_f32_sha256") != expected[t["name"]]["decoded_f32_sha256"]:
                    raise ValueError("invalid checkpoint record")
                out.append(rec)
                total += size
                progress(f"{i}/{len(ts)} {t['name']} RESUME")
                continue
            end = start + size - 1
            headers = {"Range": f"bytes={start}-{end}", "User-Agent": "llm.asm-readonly-validation"}
            resp = None
            for attempt in range(4):
                try:
                    resp = session.get(
                        artifact_url, headers=headers, timeout=(30, 180), stream=True
                    )
                    if resp.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                        resp.close()
                        time.sleep(2**attempt)
                        continue
                    break
                except requests.exceptions.RequestException as e:
                    if attempt == 3:
                        raise
                    progress(f"{i}/{len(ts)} {t['name']} retry {type(e).__name__}")
                    time.sleep(2**attempt)
            with resp:  # type: ignore[union-attr]
                if resp.status_code != 206:  # type: ignore[union-attr]
                    raise ValueError(f"expected HTTP 206 for {t['name']}, got {resp.status_code}")  # type: ignore[union-attr]
                if resp.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}":  # type: ignore[union-attr]
                    raise ValueError(f"unexpected Content-Range for {t['name']}")
                rec = verify_stream(t, resp.raw, expected[t["name"]])  # type: ignore[union-attr]
            out.append(rec)
            total += size
            progress(f"{i}/{len(ts)} {t['name']} PASS ({size} bytes)")
            if partial_path:
                Path(partial_path).write_text(
                    json.dumps(
                        {"artifact": FILE, "artifact_revision": REV, "tensors": out}, indent=2
                    )
                    + "\n"
                )
    finally:
        session.close()
    return {
        "artifact": FILE,
        "artifact_revision": REV,
        "artifact_file_size": SIZE,
        "artifact_sha256_pinned_not_recomputed": SHA,
        "tensor_count": len(out),
        "total_payload_bytes": total,
        "all_reader_hashes_match_standalone_and_payload": True,
        "retrieval": "sequential immutable-revision HTTP ranges; payloads not persisted",
        "chunk_blocks": CHUNK_BLOCKS,
        "tensors": out,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inventory", type=Path)
    p.add_argument("standalone", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    partial = a.out.with_suffix(a.out.suffix + ".partial.json")
    x = verify_inventory(
        json.loads(a.inventory.read_text()),
        json.loads(a.standalone.read_text()),
        partial_path=partial,
    )
    a.out.write_text(json.dumps(x, indent=2) + "\n")
    partial.unlink(missing_ok=True)
    print(f"PASS: {x['tensor_count']} IQ4_NL tensors / {x['total_payload_bytes']} bytes")


if __name__ == "__main__":
    main()
