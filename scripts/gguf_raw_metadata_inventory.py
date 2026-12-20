#!/usr/bin/env python3
"""Inventory GGUF tensor metadata without importing quantization enums or reading payloads."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import struct
from pathlib import Path

SCALARS = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}

# (block elements, bytes per block, name), from ggml's type traits at the
# pinned llama.cpp revision. Unknown types fail closed instead of being guessed.
GGML_TYPES = {
    0: (1, 4, "F32"),
    8: (32, 34, "Q8_0"),
    12: (256, 144, "Q4_K"),
    13: (256, 176, "Q5_K"),
    14: (256, 210, "Q6_K"),
    16: (256, 66, "IQ2_XXS"),
    17: (256, 74, "IQ2_XS"),
    18: (256, 98, "IQ3_XXS"),
    19: (256, 50, "IQ1_S"),
    20: (32, 18, "IQ4_NL"),
    21: (256, 110, "IQ3_S"),
    22: (256, 82, "IQ2_S"),
    23: (256, 136, "IQ4_XS"),
    30: (1, 2, "BF16"),
    42: (64, 18, "Q2_0"),
}


class Reader:
    def __init__(self, path: Path, special_token_ids=()):
        self.path = path
        self.file = path.open("rb")
        self.special_token_ids = frozenset(special_token_ids)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.file.close()

    # A corrupted length field must fail closed, not attempt a huge allocation.
    MAX_STRING_BYTES = 1 << 30

    def read(self, size: int) -> bytes:
        if size > self.MAX_STRING_BYTES:
            raise ValueError(f"GGUF field length {size} exceeds the reader bound")
        data = self.file.read(size)
        if len(data) != size:
            raise ValueError("truncated GGUF header")
        return data

    def unpack(self, fmt: str):
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))

    def string(self) -> str:
        (size,) = self.unpack("<Q")
        return self.read(size).decode("utf-8", errors="strict")

    def metadata_value(self, value_type: int, keep: bool, selected_indices=None):
        if value_type in SCALARS:
            value = self.unpack(SCALARS[value_type])[0]
            return value if keep else None
        if value_type == 8:
            value = self.string()
            return value if keep else None
        if value_type == 9:
            element_type, count = self.unpack("<IQ")
            if selected_indices is not None:
                if any(index < 0 or index >= count for index in selected_indices):
                    raise ValueError("selected GGUF metadata array index is out of range")
                selected = {}
                for index in range(count):
                    value = self.metadata_value(element_type, index in selected_indices)
                    if index in selected_indices:
                        selected[str(index)] = value
                return {"count": count, "selected": selected} if keep else None
            values = []
            for _ in range(count):
                value = self.metadata_value(element_type, keep)
                if keep:
                    values.append(value)
            return values if keep else None
        raise ValueError(f"unsupported GGUF metadata value type {value_type}")

    def inventory(self) -> dict:
        if self.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        version, tensor_count, kv_count = self.unpack("<IQQ")
        if version < 2:
            raise ValueError(f"unsupported GGUF version {version}")

        metadata = {}
        for _ in range(kv_count):
            key = self.string()
            (value_type,) = self.unpack("<I")
            selected_indices = None
            if (
                key in ("tokenizer.ggml.tokens", "tokenizer.ggml.token_type")
                and self.special_token_ids
            ):
                selected_indices = self.special_token_ids
            keep = (
                key
                in (
                    "general.architecture",
                    "general.alignment",
                    "tokenizer.ggml.eos_token_id",
                    "tokenizer.ggml.eot_token_id",
                    "tokenizer.ggml.vocab_size",
                    "tokenizer.ggml.vocab_size_unpadded",
                )
                or key.startswith("inkling2_loop.")
                or selected_indices is not None
            )
            if keep:
                metadata[key] = self.metadata_value(value_type, True, selected_indices)
            else:
                self.metadata_value(value_type, False)
        architecture = metadata.get("general.architecture")
        alignment = int(metadata.get("general.alignment", 32))
        if not architecture or alignment <= 0 or alignment & (alignment - 1):
            raise ValueError("missing architecture or invalid tensor alignment")

        infos = []
        names = set()
        for _ in range(tensor_count):
            name = self.string()
            if name in names:
                raise ValueError(f"duplicate tensor name: {name}")
            names.add(name)
            (rank,) = self.unpack("<I")
            if rank < 1 or rank > 4:
                raise ValueError(f"invalid rank {rank} for {name}")
            raw_shape = self.unpack(f"<{rank}Q")
            type_id, offset = self.unpack("<IQ")
            if type_id not in GGML_TYPES:
                raise ValueError(f"unknown GGML type ID {type_id} for {name}")
            # GGUF stores ggml's ne[0]-first dimension order, matching the
            # generic C API reader and the gguf Python inventory shape field.
            infos.append((name, tuple(raw_shape), type_id, offset))

        header_end = self.file.tell()
        data_offset = math.ceil(header_end / alignment) * alignment
        tensors = []
        file_size = self.path.stat().st_size
        for name, shape, type_id, relative_offset in infos:
            block_elements, block_bytes, type_name = GGML_TYPES[type_id]
            if shape[0] % block_elements:
                raise ValueError(f"dimension zero is not block-aligned for {name}")
            rows = math.prod(shape[1:])
            byte_size = (shape[0] // block_elements) * block_bytes * rows
            absolute_offset = data_offset + relative_offset
            if absolute_offset % alignment:
                raise ValueError(f"unaligned tensor offset: {name}")
            if absolute_offset + byte_size > file_size:
                raise ValueError(f"tensor extends beyond file: {name}")
            tensors.append(
                {
                    "name": name,
                    "shape": list(shape),
                    "dimensions": len(shape),
                    "type_id": type_id,
                    "type_name": type_name,
                    "offset": absolute_offset,
                    "data_offset_relative": relative_offset,
                    "byte_size": byte_size,
                    "alignment": absolute_offset % alignment,
                }
            )
        # GGUF tensor payloads must not overlap; directory order is not
        # guaranteed to be offset order, so validate on a sorted view.
        intervals = sorted(
            (tensor["offset"], tensor["offset"] + tensor["byte_size"], tensor["name"])
            for tensor in tensors
        )
        for (_start_a, end_a, name_a), (start_b, _, name_b) in itertools.pairwise(intervals):
            if start_b < end_a:
                raise ValueError(f"overlapping tensors: {name_a} / {name_b}")
        return {
            "file": self.path.name,
            "file_size": file_size,
            "reader": "scripts/gguf_raw_metadata_inventory.py",
            "metadata": metadata,
            "gguf_version": version,
            "alignment": alignment,
            "data_offset": data_offset,
            "architecture": architecture,
            "tensor_count": len(tensors),
            "tensors": tensors,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with Reader(args.gguf) as reader:
        inventory = reader.inventory()
    args.output.write_text(json.dumps(inventory, separators=(",", ":")) + "\n")
    print(
        f"PASS: parsed GGUF v{inventory['gguf_version']} header only; "
        f"{inventory['tensor_count']} tensors, type IDs "
        f"{sorted({t['type_id'] for t in inventory['tensors']})}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
