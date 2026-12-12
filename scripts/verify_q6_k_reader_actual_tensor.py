#!/usr/bin/env python3
"""Verify generic GGUF reader output against pinned actual Q6_K oracle evidence."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np

from gguf_q2_to_asmbin import GGML_Q6_K, GGUF

ARTIFACT_URL = (
    "https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/"
    "f0da1097633dd7c2f5733e4077cff861be122245/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
)
TENSOR_NAME = "blk.1.attn_k.weight"


def verify(
    inventory: dict,
    oracle_evidence: dict,
    artifact_url: str = ARTIFACT_URL,
    opener=urllib.request.urlopen,
) -> dict:
    matches = [t for t in inventory["tensors"] if t["name"] == TENSOR_NAME]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one {TENSOR_NAME} inventory record")
    tensor = matches[0]
    oracle = oracle_evidence["verification"]
    if tensor["type_id"] != 14 or tuple(tensor["shape"]) != tuple(oracle["shape"]):
        raise ValueError("pinned tensor metadata disagrees with oracle evidence")
    if tensor["offset"] != oracle["offset"] or tensor["byte_size"] != oracle["payload_bytes"]:
        raise ValueError("pinned tensor range disagrees with oracle evidence")
    start, end = tensor["offset"], tensor["offset"] + tensor["byte_size"] - 1
    request = urllib.request.Request(
        artifact_url,
        headers={"Range": f"bytes={start}-{end}", "User-Agent": "llm.asm-readonly-validation"},
    )
    with opener(request, timeout=120) as response:
        if response.status != 206:
            raise ValueError(f"expected HTTP 206; received {response.status}")
        expected_range = f"bytes {start}-{end}/{inventory['file_size']}"
        if response.headers.get("Content-Range") != expected_range:
            raise ValueError("unexpected Content-Range")
        payload = response.read(tensor["byte_size"] + 1)
    if len(payload) != tensor["byte_size"]:
        raise ValueError("range response payload length mismatch")
    reader = GGUF.__new__(GGUF)
    import io

    reader.f = io.BytesIO(payload)
    reader.tensors = {
        TENSOR_NAME: {
            "shape": tuple(tensor["shape"]),
            "type": GGML_Q6_K,
            "start": 0,
            "nbytes": tensor["byte_size"],
        }
    }
    values = reader.read_f32(TENSOR_NAME)
    payload_hash = hashlib.sha256(payload).hexdigest()
    decoded_hash = hashlib.sha256(np.asarray(values, dtype=np.float32).tobytes()).hexdigest()
    if payload_hash != oracle["payload_sha256"]:
        raise ValueError("actual payload hash disagrees with P1.53 evidence")
    if decoded_hash != oracle["decoded_f32_sha256"]:
        raise ValueError("generic reader decoded hash disagrees with compiled-oracle evidence")
    return {
        "tensor": TENSOR_NAME,
        "shape": list(tensor["shape"]),
        "type_id": 14,
        "offset": start,
        "payload_bytes": len(payload),
        "payload_sha256": payload_hash,
        "reader_decoded_f32_sha256": decoded_hash,
        "matches_compiled_oracle_evidence": True,
        "artifact_revision": "f0da1097633dd7c2f5733e4077cff861be122245",
        "retrieval": "exact immutable-revision HTTP range",
    }


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("oracle_evidence", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(
        json.loads(args.inventory.read_text()), json.loads(args.oracle_evidence.read_text())
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"PASS: {result['tensor']} generic-reader hash matches compiled oracle")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
