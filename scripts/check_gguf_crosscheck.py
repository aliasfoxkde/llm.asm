#!/usr/bin/env python3
"""Compare a Python GGUF inventory with a generic ggml C API tensor dump."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("inventory", type=Path, help="Python gguf inventory JSON")
    parser.add_argument("c_api_dump", type=Path, help="TSV from gguf_c_api_dump.cpp")
    args = parser.parse_args()

    inventory = json.loads(args.inventory.read_text())
    rows = args.c_api_dump.read_text().splitlines()
    if not rows or not rows[0].startswith("#meta\t"):
        raise SystemExit("missing C API metadata header")
    meta = rows[0].split("\t")
    if len(meta) != 11 or meta[1] != "version" or meta[3] != "alignment":
        raise SystemExit("malformed C API metadata header")
    version = int(meta[2])
    alignment = int(meta[4])
    if version < 2 or alignment <= 0:
        raise SystemExit("invalid GGUF version or alignment from C API reader")
    if int(meta[6]) != inventory["data_offset"]:
        raise SystemExit("data offset mismatch")
    if meta[8] != inventory["metadata"]["general.architecture"]:
        raise SystemExit("architecture metadata mismatch")
    if int(meta[10]) != inventory["tensor_count"]:
        raise SystemExit("tensor count mismatch")

    c_api: dict[str, tuple[list[int], int, int, int]] = {}
    for line in rows[1:]:
        name, type_id, shape, offset, byte_size = line.split("\t")
        if name in c_api:
            raise SystemExit(f"duplicate C API tensor: {name}")
        c_api[name] = (
            [int(dim) for dim in shape.split(",")],
            int(type_id),
            int(offset),
            int(byte_size),
        )
        if int(offset) % alignment:
            raise SystemExit(f"unaligned tensor offset from C API reader: {name}")

    python = {
        tensor["name"]: (
            tensor["shape"],
            tensor["type_id"],
            tensor["offset"],
            tensor["byte_size"],
        )
        for tensor in inventory["tensors"]
    }
    if len(python) != len(inventory["tensors"]):
        raise SystemExit("duplicate Python inventory tensor names")
    if python != c_api:
        missing_c_api = sorted(python.keys() - c_api.keys())
        missing_python = sorted(c_api.keys() - python.keys())
        mismatched = sorted(
            name for name in python.keys() & c_api.keys() if python[name] != c_api[name]
        )
        raise SystemExit(
            f"inventory mismatch: missing_c_api={len(missing_c_api)} "
            f"missing_python={len(missing_python)} field_mismatches={len(mismatched)}"
        )

    print(
        f"PASS: {len(python)} tensors match by name, shape, type ID, "
        f"absolute offset, and byte size; C API GGUF v{version}, alignment "
        f"{alignment}, data offset, architecture, and tensor count verified"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
