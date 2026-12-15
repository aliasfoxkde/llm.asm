#!/usr/bin/env python3
"""Stream IQ3_XXS-variant Q8_0 tensors through GGUF and a compiled C oracle."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import io
import json
import math
import subprocess
import tempfile
import time
import urllib.error
from pathlib import Path

import numpy as np
import requests
from gguf_q2_to_asmbin import GGML_Q8_0, GGUF

ROOT = Path(__file__).resolve().parents[1]
ORACLE_SOURCE = ROOT / "scripts/reference/q8_0_upstream_oracle.c"
URL = "https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/f0da1097633dd7c2f5733e4077cff861be122245/Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf"
FILE = "Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf"
REV = "f0da1097633dd7c2f5733e4077cff861be122245"
SIZE = 10608205952
SHA = "f6533d05a0f01d6187160a51dc43e136b39dcc69485c2b819fda7ade0f4611ea"
CHUNK_BLOCKS = 65536


def read_exact(stream, n):
    chunks = []
    while n:
        data = stream.read(n)
        if not data:
            raise ValueError(f"truncated Q8_0 stream, missing {n} bytes")
        chunks.append(data)
        n -= len(data)
    return b"".join(chunks)


def verify_stream(t, stream, oracle, chunk_blocks=CHUNK_BLOCKS):
    if t.get("type_id") != GGML_Q8_0 or t.get("type_name") != "Q8_0":
        raise ValueError("tensor must be GGML Q8_0 type ID 8")
    shape = tuple(int(x) for x in t["shape"])
    n = math.prod(shape)
    if n % 32:
        raise ValueError("Q8_0 element count must be divisible by 32")
    blocks = n // 32
    size = blocks * 34
    if size != int(t["byte_size"]):
        raise ValueError("inventory byte size disagrees with Q8_0 layout")
    if chunk_blocks <= 0:
        raise ValueError("chunk_blocks must be positive")
    ph = hashlib.sha256()
    rh = hashlib.sha256()
    ch = hashlib.sha256()
    for first in range(0, blocks, chunk_blocks):
        count = min(chunk_blocks, blocks - first)
        raw = read_exact(stream, count * 34)
        ph.update(raw)
        name = t["name"]
        r = GGUF.__new__(GGUF)
        r.f = io.BytesIO(raw)
        r.tensors = {
            name: {"shape": (count * 32,), "type": GGML_Q8_0, "start": 0, "nbytes": len(raw)}
        }
        py = r.read_f32(name).astype("<f4", copy=False)
        src = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        dst = (ctypes.c_float * (count * 32))()
        if oracle(src, count, dst):
            raise ValueError(f"C oracle rejected {name} block {first}")
        cv = np.ctypeslib.as_array(dst)
        if not np.array_equal(py.view("<u4"), cv.view("<u4")):
            raise ValueError(f"Python/C mismatch in {name} block {first}")
        rh.update(py.tobytes())
        ch.update(cv.astype("<f4", copy=False).tobytes())
    if stream.read(1):
        raise ValueError(f"range contains excess bytes for {t['name']}")
    return {
        "name": t["name"],
        "shape": list(shape),
        "type_id": 8,
        "offset": int(t["offset"]),
        "payload_bytes": size,
        "blocks": blocks,
        "payload_sha256": ph.hexdigest(),
        "reader_f32_sha256": rh.hexdigest(),
        "oracle_f32_sha256": ch.hexdigest(),
        "reader_matches_c_oracle": True,
        "chunk_blocks": chunk_blocks,
    }


def compile_oracle(source=ORACLE_SOURCE):
    td = tempfile.TemporaryDirectory(prefix="q8-iq3xxs-")
    so = Path(td.name) / "libq8_oracle.so"
    subprocess.run(
        ["gcc", "-O2", "-std=c11", "-shared", "-fPIC", str(source), "-o", str(so)], check=True
    )
    f = ctypes.CDLL(str(so)).ggml_q8_0_dequantize_fixture
    f.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_int64, ctypes.POINTER(ctypes.c_float)]
    f.restype = ctypes.c_int
    return td, f


def verify_inventory(
    inv, opener=None, progress=print, chunk_blocks=CHUNK_BLOCKS, partial_path=None
):
    if (
        inv.get("file") != FILE
        or inv.get("file_size") != SIZE
        or inv.get("revision") != REV
        or inv.get("artifact_sha256_pinned_not_recomputed") != SHA
    ):
        raise ValueError("inventory does not match pinned IQ3_XXS artifact")
    ts = sorted(
        (t for t in inv.get("tensors", []) if t.get("type_id") == 8), key=lambda t: t["name"]
    )
    if len(ts) != 5:
        raise ValueError("expected five pinned Q8_0 tensors")
    done = {}
    if partial_path and Path(partial_path).exists():
        part = json.loads(Path(partial_path).read_text())
        if part.get("artifact") != FILE or part.get("artifact_revision") != REV:
            raise ValueError("partial result artifact identity mismatch")
        done = {t["name"]: t for t in part.get("tensors", [])}
    session = requests.Session() if opener is None else None
    temp, oracle = compile_oracle()
    out = []
    total = 0
    try:
        for i, t in enumerate(ts, 1):
            size = int(t["byte_size"])
            start = int(t["offset"])
            if start != int(inv["data_offset"]) + int(t["data_offset_relative"]):
                raise ValueError(f"absolute/relative offset mismatch: {t['name']}")
            if t["name"] in done:
                rec = done[t["name"]]
                if not rec.get("reader_matches_c_oracle"):
                    raise ValueError(f"invalid partial record for {t['name']}")
                out.append(rec)
                total += size
                progress(f"{i}/5 {t['name']} RESUME")
                continue
            end = start + size - 1
            headers = {"Range": f"bytes={start}-{end}", "User-Agent": "llm.asm-readonly-validation"}
            response = None
            for attempt in range(4):
                try:
                    response = (
                        opener(requests.Request("GET", URL, headers=headers).prepare(), timeout=180)
                        if opener
                        else session.get(URL, headers=headers, timeout=(30, 180), stream=True)  # type: ignore[union-attr]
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
                    progress(f"{i}/5 {t['name']} retry: {type(exc).__name__}")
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
                    oracle,
                    chunk_blocks,
                )
            out.append(rec)
            total += size
            progress(f"{i}/5 {t['name']} PASS ({size} bytes)")
            if partial_path:
                Path(partial_path).write_text(
                    json.dumps(
                        {"artifact": FILE, "artifact_revision": REV, "tensors": out}, indent=2
                    )
                    + "\n"
                )
    finally:
        if session:
            session.close()
        temp.cleanup()
    return {
        "artifact": FILE,
        "artifact_revision": REV,
        "artifact_file_size": SIZE,
        "artifact_sha256_pinned_not_recomputed": SHA,
        "tensor_count": len(out),
        "total_payload_bytes": total,
        "all_reader_hashes_match_c_oracle": True,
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
    partial = a.out.with_suffix(a.out.suffix + ".partial.json")
    x = verify_inventory(
        json.loads(a.inventory.read_text()), chunk_blocks=a.chunk_blocks, partial_path=partial
    )
    a.out.write_text(json.dumps(x, indent=2) + "\n")
    partial.unlink(missing_ok=True)
    print(f"PASS: {x['tensor_count']} tensors / {x['total_payload_bytes']} bytes")


if __name__ == "__main__":
    main()
