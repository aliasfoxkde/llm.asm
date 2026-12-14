#!/usr/bin/env python3
"""Independently validate a serialized Inkling metadata sidecar against pinned evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import pairwise
from pathlib import Path

MODEL_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
GGUF_REVISION = "f0da1097633dd7c2f5733e4077cff861be122245"
FORMAT = "llm.asm.inkling-sidecar"


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def validate_sidecar(
    manifest: dict, inventory: dict, inventory_raw: bytes, metadata_report: dict, sidecar: dict
) -> dict:
    if sidecar.get("format") != FORMAT or sidecar.get("version") != 1:
        raise ValueError("unsupported sidecar format or version")
    execution = sidecar.get("execution", {})
    if execution != {
        "executable": False,
        "payload_transformed": False,
        "runtime_family_status": "unsupported",
    }:
        raise ValueError("sidecar execution claims are not fail-closed")
    model = manifest.get("base_model", {})
    if model.get("revision") != MODEL_REVISION:
        raise ValueError("manifest model revision is not pinned")
    candidate = next(
        (
            item
            for item in manifest.get("gguf_candidates", [])
            if item.get("file") == inventory.get("file")
        ),
        None,
    )
    if candidate is None or candidate.get("revision") != GGUF_REVISION:
        raise ValueError("inventory is not a pinned GGUF candidate")
    if len(inventory.get("tensors", [])) != 704:
        raise ValueError("complete 704-record source inventory required")
    source = sidecar.get("source", {})
    expected_source = {
        "repository": candidate["repository"],
        "revision": candidate["revision"],
        "file": candidate["file"],
        "sha256": candidate["sha256"],
        "file_size": candidate["bytes"],
        "gguf_version": 3,
        "data_offset": inventory["data_offset"],
        "inventory_sha256": sha256(inventory_raw),
    }
    if source != expected_source or inventory.get("file_size") != candidate["bytes"]:
        raise ValueError("serialized sidecar source identity differs from pinned evidence")
    if (
        metadata_report.get("architecture") != "inkling2_loop"
        or metadata_report.get("model_revision") != MODEL_REVISION
        or metadata_report.get("gguf_file") != candidate["file"]
        or metadata_report.get("gguf_sha256_pinned_not_recomputed") != candidate["sha256"]
        or metadata_report.get("source_inventory_sha256") != sha256(inventory_raw)
        or metadata_report.get("runtime_executable") is not False
    ):
        raise ValueError("metadata validation evidence is absent or does not match source")
    config = model.get("config", {})
    metadata_raw = json.dumps(inventory["metadata"], sort_keys=True, separators=(",", ":")).encode()
    expected_arch = {
        "name": "inkling2_loop",
        "model_revision": MODEL_REVISION,
        "metadata_sha256": sha256(metadata_raw),
        "physical_layer_count": config.get("layers"),
        "loop_start": config.get("loop_start_layer"),
        "loop_end_exclusive": config.get("loop_end_layer"),
        "loop_passes": config.get("loop_passes"),
    }
    if sidecar.get("architecture") != expected_arch:
        raise ValueError("serialized sidecar architecture metadata differs from pinned evidence")
    records = sidecar.get("tensors")
    originals = inventory["tensors"]
    if not isinstance(records, list) or len(records) != 704:
        raise ValueError("serialized sidecar must contain all 704 records")
    names = set()
    ranges = []
    keys = (
        "source_name",
        "shape",
        "rank",
        "ggml_type_id",
        "ggml_type_name",
        "source_offset",
        "data_offset_relative",
        "byte_size",
        "alignment",
    )
    original_keys = (
        "name",
        "shape",
        "dimensions",
        "type_id",
        "type_name",
        "offset",
        "data_offset_relative",
        "byte_size",
        "alignment",
    )
    for source_item, record in zip(originals, records, strict=False):
        expected = dict(zip(keys, (source_item[key] for key in original_keys), strict=False))
        if (
            record.get("runtime_supported") is not False
            or {key: record.get(key) for key in keys} != expected
        ):
            raise ValueError(
                f"serialized tensor record differs from source inventory: {source_item.get('name')}"
            )
        name = record["source_name"]
        if name in names:
            raise ValueError(f"duplicate serialized source tensor name: {name}")
        names.add(name)
        start, end = record["source_offset"], record["source_offset"] + record["byte_size"]
        if (
            record["source_offset"] != source["data_offset"] + record["data_offset_relative"]
            or record["byte_size"] <= 0
            or start < source["data_offset"]
            or end > source["file_size"]
        ):
            raise ValueError(f"serialized tensor range is invalid: {name}")
        ranges.append((start, end, name))
    if sidecar.get("unsupported_features") != [
        "loop execution",
        "recurrent state",
        "attention",
        "MoE",
        "tokenizer execution",
        "adapter application",
        "quantized tensor decoding",
    ]:
        raise ValueError("unsupported runtime feature declaration differs from v1 contract")
    ranges.sort()
    for prior, current in pairwise(ranges):
        if current[0] < prior[1]:
            raise ValueError(f"serialized tensor ranges overlap: {prior[2]} and {current[2]}")
    return {
        "schema": "llm.asm.inkling-sidecar-validation",
        "schema_version": 1,
        "sidecar_format": FORMAT,
        "sidecar_version": 1,
        "sidecar_sha256": sha256(
            json.dumps(sidecar, sort_keys=True, separators=(",", ":")).encode()
        ),
        "source_inventory_sha256": sha256(inventory_raw),
        "tensor_count": len(records),
        "source_identity_match": True,
        "all_tensor_records_match": True,
        "ranges_valid_and_non_overlapping": True,
        "runtime_executable": False,
        "payload_transformed": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--metadata-validation", type=Path, required=True)
    parser.add_argument("--sidecar", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    inventory_raw = args.inventory.read_bytes()
    result = validate_sidecar(
        json.loads(args.manifest.read_text()),
        json.loads(inventory_raw),
        inventory_raw,
        json.loads(args.metadata_validation.read_text()),
        json.loads(args.sidecar.read_text()),
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS: serialized sidecar matches all {result['tensor_count']} source records; execution remains disabled"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
