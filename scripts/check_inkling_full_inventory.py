#!/usr/bin/env python3
"""Check a metadata-only Inkling inventory against its pinned GGUF contract."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path


def _tensor_contract(inventory: dict) -> dict[str, dict]:
    tensors = inventory.get("tensors", [])
    by_name = {item.get("name"): item for item in tensors}
    if None in by_name or len(by_name) != len(tensors):
        raise ValueError("missing or duplicate tensor names")
    return by_name


def validate_full_inventory(actual: dict, golden: dict, model_manifest: dict) -> dict:
    model = model_manifest["base_model"]
    candidate = next(
        (
            item
            for item in model_manifest.get("gguf_candidates", [])
            if item.get("file") == actual.get("file")
        ),
        None,
    )
    if candidate is None or candidate.get("bytes") != actual.get("file_size"):
        raise ValueError("inventory is not the pinned model artifact")
    if actual.get("file") != golden.get("file") or actual.get("file_size") != golden.get(
        "file_size"
    ):
        raise ValueError("inventory artifact identity differs from metadata baseline")
    for key in (
        "gguf_version",
        "alignment",
        "data_offset",
        "architecture",
        "tensor_count",
        "metadata",
    ):
        if actual.get(key) != golden.get(key):
            raise ValueError(f"GGUF header/architecture metadata mismatch: {key}")
    if actual.get("architecture") != "inkling2_loop" or "inkling2_loop" not in model.get(
        "architecture", ""
    ):
        raise ValueError("unsupported architecture")

    config = model["config"]
    source_meta = actual["metadata"]
    expected_scalars = {
        "inkling2_loop.block_count": config["layers"],
        "inkling2_loop.embedding_length": config["hidden_size"],
        "inkling2_loop.loop.start": config["loop_start_layer"],
        "inkling2_loop.loop.end": config["loop_end_layer"],
        "inkling2_loop.loop.count": config["loop_passes"],
    }
    for key, value in expected_scalars.items():
        if source_meta.get(key) != value:
            raise ValueError(f"model manifest mismatch for {key}")
    if source_meta.get("inkling2_loop.loop.varying") is not False:
        raise ValueError("only fixed-count loops are supported")

    actual_tensors = _tensor_contract(actual)
    golden_tensors = _tensor_contract(golden)
    if set(actual_tensors) != set(golden_tensors):
        missing = len(set(golden_tensors) - set(actual_tensors))
        extra = len(set(actual_tensors) - set(golden_tensors))
        raise ValueError(f"tensor name inventory mismatch: missing={missing} extra={extra}")
    for name, expected in golden_tensors.items():
        found = actual_tensors[name]
        for field in (
            "shape",
            "dimensions",
            "type_id",
            "type_name",
            "offset",
            "data_offset_relative",
            "byte_size",
        ):
            if found.get(field) != expected.get(field):
                raise ValueError(f"tensor metadata mismatch: {name} field={field}")

    counts = collections.Counter()  # type: ignore[var-annotated]
    layers = collections.defaultdict(set)
    for name in actual_tensors:
        if name.startswith("blk."):
            _, layer, family = name.split(".", 2)
            key = "blk.*." + family
            counts[key] += 1
            layers[key].add(int(layer))
        else:
            counts["global"] += 1
    return {
        "file": actual["file"],
        "tensor_count": len(actual_tensors),
        "type_counts": actual.get("type_counts", {}),
        "global_tensor_count": counts["global"],
        "family_counts": dict(sorted(counts.items())),
        "family_layer_coverage": {key: len(value) for key, value in sorted(layers.items())},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("golden", type=Path)
    parser.add_argument("model_manifest", type=Path)
    parser.add_argument("--out", type=Path, help="write the verified family summary as JSON")
    args = parser.parse_args()
    result = validate_full_inventory(
        *(
            json.loads(path.read_text())
            for path in (args.inventory, args.golden, args.model_manifest)
        )
    )
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS: {result['tensor_count']} tensors, {result['global_tensor_count']} global, "
        f"{len(result['family_counts']) - 1} layer families; metadata only"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
