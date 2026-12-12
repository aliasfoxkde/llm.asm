#!/usr/bin/env python3
"""Verify and bounded-read a raw byte prefix from one pinned Inkling tensor."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from inkling_tensor_views import InklingTensorCatalog, VerifiedTensorPayloads


def sample_tensor(
    catalog: InklingTensorCatalog,
    source_path: Path,
    tensor_name: str,
    sample_bytes: int,
    chunk_bytes: int,
) -> dict:
    view = catalog.get(tensor_name)
    if sample_bytes <= 0 or chunk_bytes <= 0:
        raise ValueError("sample and chunk sizes must be positive")
    length = min(sample_bytes, view.byte_size)
    hasher = hashlib.sha256()
    remaining = length
    offset = 0
    with VerifiedTensorPayloads(catalog, source_path) as reader:
        source_hash = reader.source_sha256
        while remaining:
            size = min(chunk_bytes, remaining)
            hasher.update(reader.read_range(tensor_name, offset, size))
            offset += size
            remaining -= size
    return {
        "schema": "llm.asm.inkling-raw-payload-range-check",
        "schema_version": 1,
        "source_file": catalog.source["file"],
        "source_bytes": catalog.source["file_size"],
        "source_sha256_verified": source_hash,
        "tensor_name": view.name,
        "ggml_type_id": view.ggml_type_id,
        "tensor_absolute_offset": view.offset,
        "tensor_payload_bytes": view.byte_size,
        "sample_relative_offset": 0,
        "sample_bytes_read": length,
        "max_chunk_bytes": chunk_bytes,
        "sample_sha256": hasher.hexdigest(),
        "bytes_returned_unchanged": True,
        "payload_decoded": False,
        "conversion_performed": False,
        "inference_performed": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "inventory", "sidecar", "role_map", "source", "out"):
        parser.add_argument(f"--{name.replace('_', '-')}", dest=name, type=Path, required=True)
    parser.add_argument("--tensor", required=True)
    parser.add_argument("--sample-bytes", type=int, default=4 << 20)
    parser.add_argument("--chunk-bytes", type=int, default=256 << 10)
    args = parser.parse_args()
    catalog = InklingTensorCatalog.from_evidence(
        *(
            json.loads(path.read_text())
            for path in (args.manifest, args.inventory, args.sidecar, args.role_map)
        )
    )
    result = sample_tensor(catalog, args.source, args.tensor, args.sample_bytes, args.chunk_bytes)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS: verified source and read {result['sample_bytes_read']} raw bytes in chunks up to {result['max_chunk_bytes']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
