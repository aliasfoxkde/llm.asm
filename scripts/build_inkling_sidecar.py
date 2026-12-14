#!/usr/bin/env python3
"""Build a metadata-only Inkling sidecar from pinned inventory evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import pairwise
from pathlib import Path

MODEL_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
GGUF_REVISION = "f0da1097633dd7c2f5733e4077cff861be122245"


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def build_sidecar(
    manifest: dict, inventory: dict, inventory_raw: bytes, metadata_report: dict
) -> dict:
    model = manifest.get("base_model", {})
    if model.get("revision") != MODEL_REVISION or "inkling2_loop" not in model.get(
        "architecture", ""
    ):
        raise ValueError("model manifest is not the pinned Inkling2Loop source")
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
    if (
        len(inventory.get("tensors", [])) != 704
        or inventory.get("metadata", {}).get("general.architecture") != "inkling2_loop"
    ):
        raise ValueError("complete 704-record Inkling inventory required")
    if inventory.get("file_size") != candidate.get("bytes"):
        raise ValueError("source inventory size does not match manifest")
    if (
        metadata_report.get("architecture") != "inkling2_loop"
        or metadata_report.get("model_revision") != MODEL_REVISION
    ):
        raise ValueError("pinned metadata validation evidence required")
    if (
        metadata_report.get("gguf_file") != candidate["file"]
        or metadata_report.get("gguf_sha256_pinned_not_recomputed") != candidate["sha256"]
    ):
        raise ValueError("metadata validation evidence identifies a different artifact")
    if metadata_report.get("runtime_executable") is not False:
        raise ValueError("metadata evidence must remain non-executable")
    if metadata_report.get("validated_tensor_count") != 704 or metadata_report.get(
        "source_inventory_sha256"
    ) != sha256(inventory_raw):
        raise ValueError("metadata validation does not bind the complete input inventory")

    config = model["config"]
    metadata = inventory["metadata"]
    # Header evidence records the GGUF v3 parser output; this builder never opens payload bytes.
    tensors = []
    seen = set()
    ranges = []
    for item in inventory["tensors"]:
        name = item["name"]
        if name in seen:
            raise ValueError(f"duplicate source tensor name: {name}")
        seen.add(name)
        if item["dimensions"] != len(item["shape"]):
            raise ValueError(f"rank/shape mismatch: {name}")
        offset = item["offset"]
        length = item["byte_size"]
        if (
            item["data_offset_relative"] != offset - inventory["data_offset"]
            or offset < inventory["data_offset"]
            or length <= 0
            or offset > inventory["file_size"]
            or length > inventory["file_size"] - offset
        ):
            raise ValueError(f"invalid source tensor range: {name}")
        ranges.append((offset, offset + length, name))
        tensors.append(
            {
                "source_name": name,
                "shape": item["shape"],
                "rank": item["dimensions"],
                "ggml_type_id": item["type_id"],
                "ggml_type_name": item["type_name"],
                "source_offset": item["offset"],
                "data_offset_relative": item["data_offset_relative"],
                "byte_size": item["byte_size"],
                "alignment": item["alignment"],
                "runtime_supported": False,
            }
        )
    ranges.sort()
    for previous, current in pairwise(ranges):
        if current[0] < previous[1]:
            raise ValueError(f"overlapping source tensor ranges: {previous[2]} and {current[2]}")

    metadata_raw = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()
    return {
        "format": "llm.asm.inkling-sidecar",
        "version": 1,
        "execution": {
            "executable": False,
            "payload_transformed": False,
            "runtime_family_status": "unsupported",
        },
        "source": {
            "repository": candidate["repository"],
            "revision": candidate["revision"],
            "file": candidate["file"],
            "sha256": candidate["sha256"],
            "file_size": candidate["bytes"],
            "gguf_version": 3,
            "data_offset": inventory["data_offset"],
            "inventory_sha256": sha256(inventory_raw),
        },
        "architecture": {
            "name": "inkling2_loop",
            "model_revision": MODEL_REVISION,
            "metadata_sha256": sha256(metadata_raw),
            "physical_layer_count": config["layers"],
            "loop_start": config["loop_start_layer"],
            "loop_end_exclusive": config["loop_end_layer"],
            "loop_passes": config["loop_passes"],
        },
        "tensors": tensors,
        "unsupported_features": [
            "loop execution",
            "recurrent state",
            "attention",
            "MoE",
            "tokenizer execution",
            "adapter application",
            "quantized tensor decoding",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--metadata-validation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = args.inventory.read_bytes()
    result = build_sidecar(
        json.loads(args.manifest.read_text()),
        json.loads(raw),
        raw,
        json.loads(args.metadata_validation.read_text()),
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS: emitted {len(result['tensors'])} metadata records; no tensor payload was read or transformed"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
