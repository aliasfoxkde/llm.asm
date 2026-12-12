#!/usr/bin/env python3
"""Compare a local GGUF reader's tensor table to the pinned 704-record inventory."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from gguf_q2_to_asmbin import GGUF

PINNED_IQ3S_REVISION = "f0da1097633dd7c2f5733e4077cff861be122245"


def validate_inventory(
    inventory: dict,
    parsed_tensors: dict,
    gguf_version: int,
    file_size: int,
    source_validation: dict,
    coverage_audit: dict,
) -> dict:
    if (
        inventory.get("tensor_count") != 704
        or inventory.get("architecture") != "inkling2_loop"
        or source_validation.get("source_sha256_verified")
        != "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
        or source_validation.get("source_bytes") != inventory.get("file_size")
        or file_size != inventory.get("file_size")
        or gguf_version != inventory.get("gguf_version")
    ):
        raise ValueError(
            "local GGUF or prior full-file validation differs from pinned IQ3_S identity"
        )
    audit = next(
        (
            item
            for item in coverage_audit.get("artifacts", [])
            if item.get("file") == inventory.get("file")
        ),
        None,
    )
    if (
        audit is None
        or audit.get("tensor_count") != 704
        or audit.get("revision") != f"manifest revision {PINNED_IQ3S_REVISION}"
    ):
        raise ValueError("complete decoder coverage audit for the pinned artifact is required")
    expected = {item["name"]: item for item in inventory.get("tensors", [])}
    if len(expected) != 704 or len(parsed_tensors) != 704 or set(expected) != set(parsed_tensors):
        raise ValueError("local GGUF tensor names/count differ from the complete pinned inventory")
    counts: Counter[str] = Counter()
    total_payload = 0
    for name, item in expected.items():
        parsed = parsed_tensors[name]
        # The local reader exposes reversed GGUF dimensions as its row-major view;
        # the independent runtime inventory records the source-C/API dimension order.
        if (
            tuple(reversed(parsed["shape"])) != tuple(item["shape"])
            or parsed["type"] != item["type_id"]
            or parsed["start"] != item["offset"]
            or parsed["nbytes"] != item["byte_size"]
        ):
            raise ValueError(f"local GGUF header differs from pinned tensor metadata: {name}")
        counts[item["type_name"]] += 1
        total_payload += item["byte_size"]
    coverage_by_id = {item.get("type_id"): item for item in audit.get("types", [])}
    if set(coverage_by_id) != {item["type_id"] for item in inventory["tensors"]}:
        raise ValueError("decoder coverage audit raw type IDs differ from source inventory")
    for type_id, count in Counter(item["type_id"] for item in inventory["tensors"]).items():
        evidence = coverage_by_id[type_id]
        if (
            evidence.get("inventory_tensors") != count
            or evidence.get("actual_parity_tensors") != count
            or evidence.get("reader_actual_parity_tensors") != count
            or evidence.get("complete_actual_parity") is not True
            or evidence.get("complete_reader_actual_parity") is not True
        ):
            raise ValueError(
                f"independent decoder/reader parity coverage is incomplete for GGML type {type_id}"
            )
    return {
        "schema": "llm.asm.inkling-gguf-inventory-sweep",
        "schema_version": 1,
        "source_file": inventory["file"],
        "source_sha256_verified": source_validation["source_sha256_verified"],
        "source_bytes": file_size,
        "gguf_version": gguf_version,
        "architecture": inventory["architecture"],
        "tensor_count": len(expected),
        "payload_bytes_covered_by_tensor_records": total_payload,
        "tensor_type_counts": dict(sorted(counts.items())),
        "all_type_decoder_and_reader_oracle_coverage_complete": True,
        "coverage_audit_method": coverage_audit.get("method"),
        "all_names_shapes_types_offsets_and_sizes_match": True,
        "payload_data_read_by_sweep": False,
        "decoding_performed": False,
        "inference_performed": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--source-validation", type=Path, required=True)
    parser.add_argument("--coverage-audit", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    inventory = json.loads(args.inventory.read_text())
    source_validation = json.loads(args.source_validation.read_text())
    coverage_audit = json.loads(args.coverage_audit.read_text())
    reader = GGUF(str(args.gguf))
    try:
        import os

        size = os.fstat(reader.f.fileno()).st_size
        result = validate_inventory(
            inventory, reader.tensors, reader.version, size, source_validation, coverage_audit
        )
    finally:
        reader.f.close()
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS: local GGUF header matches all {result['tensor_count']} pinned tensor records; payloads not read"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
