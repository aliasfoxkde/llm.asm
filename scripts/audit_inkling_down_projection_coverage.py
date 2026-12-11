#!/usr/bin/env python3
"""Audit model tensor/operator evidence for the Inkling expert down projection."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
EXPECTED_WIDTHS = (1152, 2304, 128)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(inventory: dict, projection: dict, activation: dict) -> dict:
    if (
        inventory.get("file") != "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
        or inventory.get("file_size") != 11_425_259_648
    ):
        raise ValueError("tensor inventory artifact identity differs")
    if (
        projection.get("model_sha256") != MODEL_SHA256
        or activation.get("model_sha256") != MODEL_SHA256
    ):
        raise ValueError("model hash pins do not agree")
    if projection.get("pinned_llama_cpp_revision") != SOURCE_REVISION:
        raise ValueError("projection source revision differs")
    tensors = {item["name"]: item for item in inventory.get("tensors", [])}
    expected = {
        name: item
        for name, item in tensors.items()
        if name.endswith(".ffn_down_exps.weight") and item.get("type_name") == "IQ4_NL"
    }
    if not expected:
        raise ValueError("model inventory has no IQ4_NL expert down projections")
    for name, item in expected.items():
        if tuple(item.get("shape", ())) != EXPECTED_WIDTHS:
            raise ValueError(f"expert down tensor shape differs for {name}")
    records = projection.get("records", [])
    down_records = [
        item
        for item in records
        if str(item.get("tensor", "")).endswith(".ffn_down_exps.weight")
    ]
    covered_names = {str(item["tensor"]) for item in down_records}
    if covered_names != set(expected):
        raise ValueError(
            "P1.185 projection tensor set does not match model IQ4_NL expert down tensors"
        )
    if any(
        item.get("active_routes") != 64
        or item.get("inactive_routes") != 0
        or item.get("assembly_c_max_abs_error") != 0.0
        for item in down_records
    ):
        raise ValueError("P1.185 route or assembly/C parity evidence differs")
    if projection.get("active_routes") != 2880 or projection.get("iq4_nl_nodes") != len(
        records
    ):
        raise ValueError("P1.185 full-prompt projection coverage totals differ")
    if (
        activation.get("source_revision") != SOURCE_REVISION
        or len(activation.get("visits", [])) != 3
    ):
        raise ValueError("P1.240 SITU capture lineage differs")
    situ = next(
        (item for item in activation["visits"] if item.get("state_slot") == 11), None
    )
    if not situ or situ.get("activation_values") != 8 * 8 * 1152:
        raise ValueError("P1.240 layer-11 SITU output evidence missing")
    return {
        "task": "P1.241",
        "model_sha256": MODEL_SHA256,
        "source_revision": SOURCE_REVISION,
        "expert_down_tensor_shape": list(EXPECTED_WIDTHS),
        "iq4_nl_expert_down_tensors": len(expected),
        "covered_down_projection_nodes": len(down_records),
        "active_routes_per_node": 64,
        "all_down_projection_routes": projection["active_routes"],
        "assembly_c_exact": True,
        "max_upstream_error": projection["upstream_max_absolute_error"],
        "layer11_situ_values_per_visit": situ["activation_values"],
        "arithmetic_coverage_complete": True,
        "cross_capture_bridge_pending": True,
        "next": "P1.242 bridges layer-11 SITU outputs and selected expert IDs to P1.185 down-projection activation/output routes",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--projection", type=Path, required=True)
    parser.add_argument("--activation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    inventory = json.loads(args.inventory.read_text())
    projection = json.loads(args.projection.read_text())
    activation = json.loads(args.activation.read_text())
    result = audit(inventory, projection, activation)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        "PASS expert down-projection formats and arithmetic evidence cover the pinned IQ3_S model"
    )


if __name__ == "__main__":
    main()
