#!/usr/bin/env python3
"""Stream pinned IQ3_S tensor ranges through GGUF.read_f32 and compare P1.63 hashes."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import urllib.request
from pathlib import Path


from gguf_iq3_s import BLOCK_BYTES
from gguf_q2_to_asmbin import GGML_IQ3_S, GGUF
from verify_actual_iq3_s_inventory import (
    ARTIFACT_FILE,
    ARTIFACT_SHA256,
    ARTIFACT_SIZE,
    ARTIFACT_URL,
    EXPECTED_TENSORS,
    _read_exact,
)

ROOT = Path(__file__).resolve().parents[1]
CHUNK_BLOCKS = 16384


def verify_stream(tensor: dict, reference: dict, stream, chunk_blocks: int = CHUNK_BLOCKS) -> dict:
    if tensor.get("type_id") != 21 or tensor.get("type_name") != "IQ3_S":
        raise ValueError("tensor must be GGML IQ3_S type ID 21")
    if tensor.get("name") != reference.get("name"):
        raise ValueError("tensor does not match the reference record")
    shape = tuple(int(dim) for dim in tensor["shape"])
    elements = math.prod(shape)
    if elements % 256:
        raise ValueError("IQ3_S element count must be divisible by 256")
    blocks = elements // 256
    expected_bytes = blocks * BLOCK_BYTES
    if (
        tensor.get("byte_size") != expected_bytes
        or reference.get("payload_bytes") != expected_bytes
    ):
        raise ValueError("inventory/reference byte size disagrees with IQ3_S block layout")
    if tuple(reference.get("shape", ())) != shape or reference.get("type_id") != 21:
        raise ValueError("tensor shape/type differs from the P1.63 reference")
    if chunk_blocks <= 0:
        raise ValueError("chunk_blocks must be positive")

    payload_hash = hashlib.sha256()
    decoded_hash = hashlib.sha256()
    for first in range(0, blocks, chunk_blocks):
        count = min(chunk_blocks, blocks - first)
        raw = _read_exact(stream, count * BLOCK_BYTES)
        payload_hash.update(raw)
        reader = GGUF.__new__(GGUF)
        reader.f = io.BytesIO(raw)
        name = tensor["name"]
        reader.tensors = {
            name: {"shape": (count * 256,), "type": GGML_IQ3_S, "start": 0, "nbytes": len(raw)}
        }
        values = reader.read_f32(name)
        decoded_hash.update(values.astype("<f4", copy=False).tobytes())
    if stream.read(1):
        raise ValueError(f"ranged response exceeds payload size for {tensor['name']}")
    actual_payload = payload_hash.hexdigest()
    actual_decoded = decoded_hash.hexdigest()
    if actual_payload != reference["payload_sha256"]:
        raise ValueError(f"generic-reader payload hash differs from P1.63: {tensor['name']}")
    if actual_decoded != reference["decoded_f32_sha256"]:
        raise ValueError(f"generic-reader decoded hash differs from P1.63 oracle: {tensor['name']}")
    return {
        "name": tensor["name"],
        "shape": list(shape),
        "type_id": 21,
        "offset": tensor["offset"],
        "payload_bytes": expected_bytes,
        "blocks": blocks,
        "payload_sha256": actual_payload,
        "reader_decoded_f32_sha256": actual_decoded,
        "matches_p1_63_payload": True,
        "matches_p1_63_oracle_f32": True,
        "chunk_blocks": chunk_blocks,
    }


def verify_inventory(
    inventory: dict,
    reference: dict,
    artifact_url: str = ARTIFACT_URL,
    opener=urllib.request.urlopen,
    progress=print,
    chunk_blocks: int = CHUNK_BLOCKS,
) -> dict:
    if inventory.get("file") != ARTIFACT_FILE or inventory.get("file_size") != ARTIFACT_SIZE:
        raise ValueError("inventory does not match the pinned IQ3_S GGUF artifact")
    if reference.get("artifact_revision") != "f0da1097633dd7c2f5733e4077cff861be122245":
        raise ValueError("P1.63 reference uses a different artifact revision")
    if reference.get("artifact_sha256_pinned_not_recomputed") != ARTIFACT_SHA256:
        raise ValueError("P1.63 reference artifact hash does not match the pinned manifest")
    if reference.get("artifact_file_size") != ARTIFACT_SIZE:
        raise ValueError("P1.63 reference artifact size does not match the pinned manifest")
    tensors = sorted(
        (t for t in inventory.get("tensors", []) if t.get("type_id") == 21), key=lambda t: t["name"]
    )
    if {t["name"] for t in tensors} != EXPECTED_TENSORS or len(tensors) != 4:
        raise ValueError("pinned IQ3_S tensor inventory changed")
    references = {t["name"]: t for t in reference.get("tensors", [])}
    if set(references) != EXPECTED_TENSORS or reference.get("tensor_count") != 4:
        raise ValueError("P1.63 reference does not contain all expected tensors")
    if inventory.get("data_offset") is None:
        raise ValueError("inventory is missing GGUF data_offset")

    results = []
    total = 0
    for index, tensor in enumerate(tensors, 1):
        start = int(tensor["offset"])
        length = int(tensor["byte_size"])
        if start != int(inventory["data_offset"]) + int(tensor["data_offset_relative"]):
            raise ValueError(f"absolute/relative tensor offset mismatch: {tensor['name']}")
        end = start + length - 1
        request = urllib.request.Request(
            artifact_url,
            headers={"Range": f"bytes={start}-{end}", "User-Agent": "llm.asm-readonly-validation"},
        )
        with opener(request, timeout=120) as response:
            if response.status != 206:
                raise ValueError(
                    f"expected HTTP 206 for {tensor['name']}; received {response.status}"
                )
            expected_range = f"bytes {start}-{end}/{ARTIFACT_SIZE}"
            if response.headers.get("Content-Range") != expected_range:
                raise ValueError(f"unexpected Content-Range for {tensor['name']}")
            result = verify_stream(tensor, references[tensor["name"]], response, chunk_blocks)
        results.append(result)
        total += length
        progress(f"{index}/{len(tensors)} {tensor['name']} PASS ({length} bytes)")
    return {
        "artifact": ARTIFACT_FILE,
        "artifact_revision": "f0da1097633dd7c2f5733e4077cff861be122245",
        "artifact_file_size": ARTIFACT_SIZE,
        "artifact_sha256_pinned_not_recomputed": ARTIFACT_SHA256,
        "tensor_count": len(results),
        "total_payload_bytes": total,
        "all_reader_hashes_match_p1_63": True,
        "retrieval": "sequential immutable-revision HTTP range requests; payloads not persisted",
        "chunk_blocks": chunk_blocks,
        "tensors": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("p1_63_reference", type=Path)
    parser.add_argument("--url", default=ARTIFACT_URL)
    parser.add_argument("--chunk-blocks", type=int, default=CHUNK_BLOCKS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify_inventory(
        json.loads(args.inventory.read_text()),
        json.loads(args.p1_63_reference.read_text()),
        artifact_url=args.url,
        chunk_blocks=args.chunk_blocks,
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS: {result['tensor_count']} IQ3_S tensors / {result['total_payload_bytes']} bytes; reader hashes match P1.63"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
