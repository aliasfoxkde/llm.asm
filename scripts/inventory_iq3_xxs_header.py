#!/usr/bin/env python3
"""Fetch the pinned IQ3_XXS GGUF header and retain tensor metadata only."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import time
from collections import Counter
from pathlib import Path

import requests
from gguf_raw_metadata_inventory import Reader

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs/history/evidence/2026-12-04-p1-83-iq2-s-inventory.json"
URL = "https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/f0da1097633dd7c2f5733e4077cff861be122245/Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf"
FILE = "Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf"
REV = "f0da1097633dd7c2f5733e4077cff861be122245"
SIZE = 10608205952
HEADER_END = 11977855
HEADER_SHA = "7f05c23c2604e70ab30dc7ee9d86e1da0d8820454608043a72a07a4f8d1c008b"


def validate_header_response(status, headers, raw):
    expected = f"bytes=0-{HEADER_END}"
    actual = headers.get("Content-Range")
    if status != 206:
        raise ValueError(f"expected HTTP 206 for {expected}, got {status}")
    if actual != f"bytes 0-{HEADER_END}/{SIZE}":
        raise ValueError(f"unexpected Content-Range: {actual}")
    if len(raw) != HEADER_END + 1:
        raise ValueError("header range length mismatch")
    digest = hashlib.sha256(raw).hexdigest()
    if digest != HEADER_SHA:
        raise ValueError(f"header SHA256 mismatch: {digest}")
    return digest


def build_inventory(raw, source_inventory):
    if len(raw) != HEADER_END + 1 or hashlib.sha256(raw).hexdigest() != HEADER_SHA:
        raise ValueError("header does not match pinned range evidence")
    counts = {str(k): int(v) for k, v in source_inventory["ggml_type_counts"].items()}
    with tempfile.TemporaryDirectory(prefix="iq3-xxs-header-") as temp:
        path = Path(temp) / FILE
        with path.open("wb") as f:
            f.write(raw)
            f.truncate(SIZE)
        with Reader(path) as reader:
            parsed = reader.inventory()
    parsed_counts = {
        str(k): int(v) for k, v in sorted(Counter(t["type_id"] for t in parsed["tensors"]).items())
    }
    if parsed["file_size"] != SIZE or parsed["tensor_count"] != 704:
        raise ValueError("parsed GGUF identity/count mismatch")
    if parsed["architecture"] != "inkling2_loop":
        raise ValueError(f"expected Inkling2Loop architecture, got {parsed['architecture']!r}")
    if parsed["data_offset"] != HEADER_END + 1:
        raise ValueError("data offset disagrees with exact header end")
    if parsed_counts != counts:
        raise ValueError("per-type counts disagree with pinned P1.83 inventory")
    if len({t["name"] for t in parsed["tensors"]}) != 704:
        raise ValueError("tensor names are not unique")
    return {
        "file": FILE,
        "repository": "ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF",
        "revision": REV,
        "file_size": SIZE,
        "artifact_sha256_pinned_not_recomputed": source_inventory[
            "artifact_sha256_pinned_not_recomputed"
        ],
        "header_range": f"bytes=0-{HEADER_END}",
        "header_range_sha256": HEADER_SHA,
        "header_bytes": len(raw),
        "header_matches_p1_83": True,
        "metadata_only_no_tensor_payloads_read": True,
        "parser": "scripts/gguf_raw_metadata_inventory.py",
        "architecture": parsed["architecture"],
        "metadata": parsed["metadata"],
        "data_offset": parsed["data_offset"],
        "tensor_count": parsed["tensor_count"],
        "ggml_type_counts": parsed_counts,
        "tensors": parsed["tensors"],
    }


def fetch(url=URL, session=None, progress=print):
    owns = session is None
    s = session or requests.Session()
    headers = {"Range": f"bytes=0-{HEADER_END}", "User-Agent": "llm.asm-readonly-validation"}
    try:
        for attempt in range(4):
            try:
                response = s.get(url, headers=headers, timeout=(30, 180))
                raw = response.content
                digest = validate_header_response(response.status_code, response.headers, raw)
                progress(f"PASS: exact GGUF header range ({len(raw)} bytes), SHA256 {digest}")
                return raw
            except (requests.exceptions.RequestException, ValueError) as exc:
                if attempt == 3:
                    raise
                progress(
                    f"retry header range after transient/validation error: {type(exc).__name__}"
                )
                time.sleep(2**attempt)
    finally:
        if owns:
            s.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    raw = fetch()
    source = json.loads(SOURCE.read_text())
    result = build_inventory(raw, source)
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS: {result['tensor_count']} tensors / {len(result['ggml_type_counts'])} GGML types; header only"
    )


if __name__ == "__main__":
    main()
