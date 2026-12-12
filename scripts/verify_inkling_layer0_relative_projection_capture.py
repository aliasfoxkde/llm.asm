#!/usr/bin/env python3
"""Verify the pinned layer-0 relative-position CPU capture structure and values."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
EXPECTED = {
    "relative_projection_input": ("F32", (2304, 8, 1, 1)),
    "relative_projection_output": ("F32", (384, 8, 1, 1)),
    "rcur_output": ("F32", (16, 24, 8, 1)),
}


def parse(path: Path) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        lines = stream.read().splitlines()
    if not lines or lines[0] != "format\tinkling-layer0-relative-projection-v1":
        raise ValueError("unsupported relative projection capture format")
    header: dict[str, str] = {}
    records: dict[str, dict[str, str]] = {}
    current: dict[str, str] | None = None
    role = ""
    for line in lines[1:]:
        if line == "visit_end":
            if current is not None:
                records[role] = current
                current = None
            continue
        key, sep, value = line.partition("\t")
        if not sep:
            raise ValueError("malformed capture field")
        if key == "role":
            if current is not None:
                records[role] = current
            role = value
            if role in records:
                raise ValueError(f"duplicate capture role {role}")
            current = {}
        elif current is not None:
            if key in current:
                raise ValueError(f"duplicate role field {key}")
            current[key] = value
        elif key == "format":
            continue
        else:
            if key in header:
                raise ValueError(f"duplicate header field {key}")
            header[key] = value
    if current is not None:
        records[role] = current
    return header, records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--capture-source-sha256", required=True)
    parser.add_argument("--capture-binary-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.model_sha256 != MODEL_SHA256:
        raise ValueError("model SHA-256 differs from the pinned IQ3_S model")
    header, records = parse(args.capture)
    expected_header = {
        "source_revision": SOURCE_REVISION,
        "prompt": "What is 1 + 1?",
        "prompt_token_count": "8",
        "rcur_callback": "Rcur-0",
    }
    if any(header.get(key) != value for key, value in expected_header.items()):
        raise ValueError("capture header differs from the pinned source/prompt contract")
    if set(records) != set(EXPECTED):
        raise ValueError("capture roles differ from the expected input/projection/Rcur contract")
    role_results = {}
    for role, (expected_type, expected_shape) in EXPECTED.items():
        item = records[role]
        shape = tuple(int(value) for value in item["shape"].split(","))
        if item.get("type", "").upper() != expected_type or shape != expected_shape:
            raise ValueError(f"capture tensor contract differs for {role}")
        if (
            role == "relative_projection_output"
            and item.get("source0_name") != "blk.0.attn_rel.weight"
        ):
            raise ValueError("raw projection does not use the pinned BF16 weight")
        if role == "rcur_output" and item.get("node_name") != "Rcur-0":
            raise ValueError("post-clip callback node identity differs")
        values = [float.fromhex(value) for value in item["values_hex"].split(",")]
        if len(values) != math.prod(expected_shape) or not all(
            math.isfinite(value) for value in values
        ):
            raise ValueError(f"capture values are incomplete or non-finite for {role}")
        role_results[role] = {
            "node_name": item["node_name"],
            "shape": list(expected_shape),
            "finite_values": len(values),
        }
    result = {
        "task": "P1.341",
        "source_revision": SOURCE_REVISION,
        "model_sha256": MODEL_SHA256,
        "capture_source_sha256": args.capture_source_sha256,
        "capture_binary_sha256": args.capture_binary_sha256,
        "capture_sha256": hashlib.sha256(args.capture.read_bytes()).hexdigest(),
        "roles": role_results,
        "all_values_finite": True,
        "arithmetic_parity_claim": False,
        "gpu_or_performance_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS P1.341 layer-0 relative projection input, raw output, and Rcur capture")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
