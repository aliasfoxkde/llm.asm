#!/usr/bin/env python3
"""Validate actual IQ3_XXS F32 tensor reads against direct little-endian identity."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import requests
from gguf_q2_to_asmbin import GGML_F32, GGUF

URL = "https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/f0da1097633dd7c2f5733e4077cff861be122245/Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf"
FILE = "Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf"
SIZE = 10608205952
SHA = "f6533d05a0f01d6187160a51dc43e136b39dcc69485c2b819fda7ade0f4611ea"
CHUNK_ELEMENTS = 65536


def verify_stream(t, stream, chunk_elements=CHUNK_ELEMENTS):
    if t.get("type_id") != GGML_F32 or t.get("type_name") != "F32":
        raise ValueError("tensor must be GGML F32 type ID 0")
    shape = tuple(int(x) for x in t["shape"])
    n = math.prod(shape)
    if n * 4 != int(t["byte_size"]):
        raise ValueError("inventory byte size disagrees with F32 layout")
    if chunk_elements <= 0:
        raise ValueError("chunk_elements must be positive")
    ph = hashlib.sha256()
    rh = hashlib.sha256()
    oh = hashlib.sha256()
    for first in range(0, n, chunk_elements):
        count = min(chunk_elements, n - first)
        raw = stream.read(count * 4)
        if len(raw) != count * 4:
            raise ValueError(f"truncated F32 stream at element {first}")
        ph.update(raw)
        name = t["name"]
        r = GGUF.__new__(GGUF)
        r.f = io.BytesIO(raw)
        r.tensors = {name: {"shape": (count,), "type": GGML_F32, "start": 0, "nbytes": len(raw)}}
        values = r.read_f32(name).astype("<f4", copy=False)
        direct = np.frombuffer(raw, dtype="<f4")
        if not np.array_equal(values.view("<u4"), direct.view("<u4")):
            raise ValueError(f"F32 direct identity mismatch in {name} at element {first}")
        rh.update(values.tobytes())
        oh.update(direct.tobytes())
    if stream.read(1):
        raise ValueError(f"range contains excess bytes for {t['name']}")
    return {
        "name": t["name"],
        "shape": list(shape),
        "type_id": 0,
        "offset": int(t["offset"]),
        "payload_bytes": n * 4,
        "payload_sha256": ph.hexdigest(),
        "reader_f32_sha256": rh.hexdigest(),
        "direct_f32_sha256": oh.hexdigest(),
        "reader_matches_direct_identity": True,
        "chunk_elements": chunk_elements,
    }


def verify_inventory(
    inv,
    artifact_url=URL,
    opener=None,
    progress=print,
    chunk_elements=CHUNK_ELEMENTS,
    partial_path=None,
):
    if (
        inv.get("file") != FILE
        or inv.get("file_size") != SIZE
        or inv.get("artifact_sha256_pinned_not_recomputed") != SHA
    ):
        raise ValueError("inventory does not match pinned IQ3_XXS artifact")
    ts = sorted(
        (t for t in inv.get("tensors", []) if t.get("type_id") == 0), key=lambda t: t["name"]
    )
    if len(ts) != 478:
        raise ValueError("expected 478 pinned F32 tensors")
    out = []
    total = 0
    completed = {}
    if partial_path and Path(partial_path).exists():
        partial = json.loads(Path(partial_path).read_text())
        if (
            partial.get("artifact") != FILE
            or partial.get("artifact_revision") != inv.get("revision")
            or partial.get("chunk_elements") != chunk_elements
        ):
            raise ValueError("partial evidence identity or chunk policy mismatch")
        completed = {t["name"]: t for t in partial.get("tensors", [])}
    session = requests.Session() if opener is None else None
    for i, t in enumerate(ts, 1):
        start = int(t["offset"])
        size = int(t["byte_size"])
        if start != int(inv["data_offset"]) + int(t["data_offset_relative"]):
            raise ValueError(f"absolute/relative offset mismatch: {t['name']}")
        if t["name"] in completed:
            record = completed[t["name"]]
            if not record.get("reader_matches_direct_identity"):
                raise ValueError(f"invalid partial result for {t['name']}")
            out.append(record)
            total += size
            progress(f"{i}/{len(ts)} {t['name']} RESUME (hashes retained)")
            continue
        end = start + size - 1
        req = urllib.request.Request(
            artifact_url,
            headers={"Range": f"bytes={start}-{end}", "User-Agent": "llm.asm-readonly-validation"},
        )
        response = None
        for attempt in range(4):
            try:
                if opener is not None:
                    response = opener(req, timeout=180)
                else:
                    response = session.get(  # type: ignore[union-attr]
                        artifact_url,
                        headers=dict(req.header_items()),
                        timeout=(30, 180),
                        stream=True,
                    )
                status = getattr(response, "status", getattr(response, "status_code", None))
                if status in (429, 500, 502, 503, 504) and attempt < 3:
                    response.close()
                    time.sleep(2**attempt)
                    continue
                break
            except (requests.exceptions.RequestException, urllib.error.URLError) as exc:
                if attempt == 3:
                    raise
                progress(
                    f"{i}/{len(ts)} {t['name']} retry after transient request error: {type(exc).__name__}"
                )
                time.sleep(2**attempt)
        with response:  # type: ignore[union-attr]
            status = getattr(response, "status", getattr(response, "status_code", None))
            if status != 206:
                raise ValueError(f"expected HTTP 206 for {t['name']}, got {status}")
            if response.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}":  # type: ignore[union-attr]
                raise ValueError(f"unexpected Content-Range for {t['name']}")
            rec = verify_stream(
                t,
                response.raw if hasattr(response, "raw") else response,  # type: ignore[union-attr]
                chunk_elements,
            )
        out.append(rec)
        total += size
        progress(f"{i}/{len(ts)} {t['name']} PASS ({size} bytes)")
        if partial_path:
            Path(partial_path).write_text(
                json.dumps(
                    {
                        "artifact": FILE,
                        "artifact_revision": inv["revision"],
                        "chunk_elements": chunk_elements,
                        "tensors": out,
                    },
                    indent=2,
                )
                + "\n"
            )
    if session:
        session.close()
    return {
        "artifact": FILE,
        "artifact_revision": inv["revision"],
        "artifact_file_size": SIZE,
        "artifact_sha256_pinned_not_recomputed": SHA,
        "tensor_count": len(out),
        "total_payload_bytes": total,
        "all_reader_hashes_match_direct_identity": True,
        "retrieval": "sequential immutable-revision HTTP ranges; tensor payloads not persisted",
        "chunk_elements": chunk_elements,
        "tensors": out,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inventory", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--chunk-elements", type=int, default=CHUNK_ELEMENTS)
    a = p.parse_args()
    partial = a.out.with_suffix(a.out.suffix + ".partial.json")
    x = verify_inventory(
        json.loads(a.inventory.read_text()), chunk_elements=a.chunk_elements, partial_path=partial
    )
    a.out.write_text(json.dumps(x, indent=2) + "\n")
    partial.unlink(missing_ok=True)
    print(f"PASS: {x['tensor_count']} tensors / {x['total_payload_bytes']} bytes")


if __name__ == "__main__":
    main()
