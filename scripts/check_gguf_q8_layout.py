#!/usr/bin/env python3
"""Validate header-only Q8_0 block sizes against upstream 34-byte blocks."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def check_inventory(inventory: dict) -> dict:
    if inventory.get("architecture") != "inkling2_loop":
        raise ValueError("unexpected architecture")
    records = []
    for tensor in inventory.get("tensors", []):
        if tensor.get("type_id") != 8:
            continue
        elements = math.prod(tensor["shape"])
        if elements % 32:
            raise ValueError(f"{tensor['name']}: Q8_0 elements are not block aligned")
        expected = elements // 32 * 34
        padding = tensor["byte_size"] - expected
        if not 0 <= padding < inventory.get("alignment", 32):
            raise ValueError(f"{tensor['name']}: Q8_0 byte size disagrees with block layout")
        records.append(
            {
                "name": tensor["name"],
                "shape": tensor["shape"],
                "elements": elements,
                "blocks": elements // 32,
                "expected_payload_bytes": expected,
                "container_padding_bytes": padding,
            }
        )
    if not records:
        raise ValueError("inventory contains no Q8_0 tensors")
    return {
        "architecture": inventory["architecture"],
        "tensor_count": len(records),
        "block_bytes": 34,
        "block_elements": 32,
        "tensors": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = check_inventory(json.loads(args.inventory.read_text()))
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"PASS: {summary['tensor_count']} Q8_0 tensors match 34-byte blocks and alignment")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
