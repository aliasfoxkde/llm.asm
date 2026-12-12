#!/usr/bin/env python3
"""Run actual IQ4_NL, Q4_K and Q5_K payloads through the generic GGUF reader."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np

from gguf_q2_to_asmbin import GGML_IQ4_NL, GGML_Q4_K, GGML_Q5_K, GGUF

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_URL = (
    "https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/"
    "f0da1097633dd7c2f5733e4077cff861be122245/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
)
TYPE_IDS = {"IQ4_NL": GGML_IQ4_NL, "Q4_K": GGML_Q4_K, "Q5_K": GGML_Q5_K}


def _records(document: dict) -> list[dict]:
    found = []
    if "verification" in document:
        found.append(document["verification"])
    for key, value in document.items():
        if key.startswith("remaining_") and isinstance(value, dict):
            found.extend(value.get("tensors", []))
    return found


def verify_payload(tensor: dict, payload: bytes, expected: dict) -> dict:
    type_name = tensor["type_name"]
    if type_name not in TYPE_IDS or tensor["type_id"] != TYPE_IDS[type_name]:
        raise ValueError(
            f"unsupported or inconsistent tensor type: {type_name}/{tensor['type_id']}"
        )
    if tensor["name"] != expected["name"] or tuple(tensor["shape"]) != tuple(expected["shape"]):
        raise ValueError("tensor metadata disagrees with oracle evidence")
    if tensor["offset"] != expected["offset"] or tensor["byte_size"] != expected["payload_bytes"]:
        raise ValueError("tensor range disagrees with oracle evidence")
    if len(payload) != tensor["byte_size"]:
        raise ValueError("payload length mismatch")
    payload_hash = hashlib.sha256(payload).hexdigest()
    if payload_hash != expected["payload_sha256"]:
        raise ValueError(f"payload hash mismatch: {tensor['name']}")
    reader = GGUF.__new__(GGUF)
    import io

    reader.f = io.BytesIO(payload)
    reader.tensors = {
        tensor["name"]: {
            "shape": tuple(tensor["shape"]),
            "type": TYPE_IDS[type_name],
            "start": 0,
            "nbytes": tensor["byte_size"],
        }
    }
    values = reader.read_f32(tensor["name"])
    decoded_hash = hashlib.sha256(np.asarray(values, dtype=np.float32).tobytes()).hexdigest()
    if decoded_hash != expected["decoded_f32_sha256"]:
        raise ValueError(f"generic-reader decoded hash mismatch: {tensor['name']}")
    return {
        "name": tensor["name"],
        "shape": list(tensor["shape"]),
        "type_name": type_name,
        "type_id": tensor["type_id"],
        "offset": tensor["offset"],
        "payload_bytes": len(payload),
        "payload_sha256": payload_hash,
        "reader_decoded_f32_sha256": decoded_hash,
        "matches_compiled_oracle_evidence": True,
    }


def verify_inventory(
    inventory: dict,
    evidence_docs: list[dict],
    artifact_url: str = ARTIFACT_URL,
    opener=urllib.request.urlopen,
    progress=print,
) -> dict:
    selected = sorted(
        (t for t in inventory["tensors"] if t.get("type_name") in TYPE_IDS),
        key=lambda t: (t["type_id"], t["name"]),
    )
    expected = {}
    for document in evidence_docs:
        for record in _records(document):
            if record["name"] in expected:
                raise ValueError(f"duplicate oracle evidence for {record['name']}")
            expected[record["name"]] = record
    counts = {name: sum(t["type_name"] == name for t in selected) for name in TYPE_IDS}
    if counts != {"IQ4_NL": 21, "Q4_K": 22, "Q5_K": 29}:
        raise ValueError(f"pinned quantized tensor counts changed: {counts}")
    if {t["name"] for t in selected} != set(expected):
        raise ValueError("pinned inventory and oracle evidence tensor names differ")
    records = []
    total = 0
    for index, tensor in enumerate(selected, 1):
        start = tensor["offset"]
        end = start + tensor["byte_size"] - 1
        request = urllib.request.Request(
            artifact_url,
            headers={"Range": f"bytes={start}-{end}", "User-Agent": "llm.asm-readonly-validation"},
        )
        with opener(request, timeout=120) as response:
            if response.status != 206:
                raise ValueError(
                    f"expected HTTP 206 for {tensor['name']}; received {response.status}"
                )
            if (
                response.headers.get("Content-Range")
                != f"bytes {start}-{end}/{inventory['file_size']}"
            ):
                raise ValueError(f"unexpected Content-Range for {tensor['name']}")
            payload = response.read(tensor["byte_size"] + 1)
        record = verify_payload(tensor, payload, expected[tensor["name"]])
        records.append(record)
        total += len(payload)
        progress(
            f"{index}/{len(selected)} {tensor['type_name']} {tensor['name']} PASS ({len(payload)} bytes)"
        )
    return {
        "tensor_counts": counts,
        "total_tensor_count": len(records),
        "total_payload_bytes": total,
        "artifact_revision": "f0da1097633dd7c2f5733e4077cff861be122245",
        "retrieval": "sequential immutable-revision HTTP ranges",
        "all_generic_reader_hashes_match_compiled_oracle_evidence": True,
        "tensors": records,
    }


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("oracle_evidence", nargs="+", type=Path)
    parser.add_argument("--url", default=ARTIFACT_URL)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify_inventory(
        json.loads(args.inventory.read_text()),
        [json.loads(path.read_text()) for path in args.oracle_evidence],
        args.url,
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS: generic reader matched oracle hashes for {result['total_tensor_count']} IQ4_NL/Q4_K/Q5_K tensors"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
