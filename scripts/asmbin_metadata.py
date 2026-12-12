#!/usr/bin/env python3
"""Versioned tensor descriptor table for the next .asmbin container revision."""

from dataclasses import dataclass
import struct

MAGIC = b"ATMD"
VERSION = 1
HEADER = struct.Struct("<4sHHII")
ENTRY = struct.Struct("<IIHHB3xIIQQ")
HEADER_BYTES = HEADER.size
ENTRY_BYTES = ENTRY.size
GLOBAL_LAYER = 0xFFFFFFFF

DTYPE_F32 = 1
DTYPE_Q8 = 2
DTYPE_Q4_0 = 3

LAYOUT_F32 = 1
LAYOUT_Q8_SPLIT_F16 = 2
LAYOUT_Q8_SPLIT_F32 = 3
LAYOUT_Q4_0 = 4

TENSOR_IDS = {
    "embedding": 1,
    "input_norm": 2,
    "q_norm": 3,
    "k_norm": 4,
    "post_norm": 5,
    "q_proj": 6,
    "k_proj": 7,
    "v_proj": 8,
    "o_proj": 9,
    "gate_proj": 10,
    "up_proj": 11,
    "down_proj": 12,
    "final_norm": 13,
    "lm_head": 14,
}
KNOWN_IDS = frozenset(TENSOR_IDS.values())


@dataclass(frozen=True)
class TensorDescriptor:
    tensor_id: int
    layer: int
    dtype: int
    layout: int
    dims: tuple
    offset: int
    length: int


def expected_length(desc):
    if desc.layout == LAYOUT_F32 and desc.dtype == DTYPE_F32:
        if len(desc.dims) not in (1, 2):
            raise ValueError("F32 tensor descriptor must have rank 1 or 2")
        return _product(desc.dims) * 4
    if len(desc.dims) != 2:
        raise ValueError("quantized tensor descriptors must have rank 2")
    rows, cols = desc.dims
    if desc.layout == LAYOUT_Q8_SPLIT_F16 and desc.dtype == DTYPE_Q8:
        if cols % 32:
            raise ValueError("Q8 row width must be divisible by 32")
        return rows * (cols + (cols // 32) * 2)
    if desc.layout == LAYOUT_Q8_SPLIT_F32 and desc.dtype == DTYPE_Q8:
        if cols % 32:
            raise ValueError("Q8 row width must be divisible by 32")
        return rows * (cols + (cols // 32) * 4)
    if desc.layout == LAYOUT_Q4_0 and desc.dtype == DTYPE_Q4_0:
        if cols % 32:
            raise ValueError("Q4_0 row width must be divisible by 32")
        return rows * (cols // 32) * 18
    raise ValueError("unsupported tensor dtype/layout combination")


def _product(values):
    result = 1
    for value in values:
        result *= value
    return result


def encode_table(descriptors):
    descriptors = tuple(descriptors)
    seen = set()
    body = bytearray()
    for desc in descriptors:
        if desc.tensor_id not in KNOWN_IDS:
            raise ValueError("unknown tensor id")
        if desc.layer != GLOBAL_LAYER and not 0 <= desc.layer < GLOBAL_LAYER:
            raise ValueError("invalid layer index")
        if not 1 <= len(desc.dims) <= 2 or any(not 0 < d <= 0xFFFFFFFF for d in desc.dims):
            raise ValueError("invalid tensor dimensions")
        key = (desc.tensor_id, desc.layer)
        if key in seen:
            raise ValueError("duplicate tensor descriptor")
        seen.add(key)
        if not 0 <= desc.offset <= 0xFFFFFFFFFFFFFFFF or not 0 < desc.length <= 0xFFFFFFFFFFFFFFFF:
            raise ValueError("invalid tensor range")
        if expected_length(desc) != desc.length:
            raise ValueError("tensor length does not match dimensions and layout")
        dims = (*desc.dims, 0)[:2]
        body.extend(
            ENTRY.pack(
                desc.tensor_id,
                desc.layer,
                desc.dtype,
                desc.layout,
                len(desc.dims),
                *dims,
                desc.offset,
                desc.length,
            )
        )
    ranges = sorted((d.offset, d.offset + d.length) for d in descriptors)
    if any(start < previous_end for (_, previous_end), (start, _) in zip(ranges, ranges[1:])):
        raise ValueError("tensor data ranges overlap")
    return HEADER.pack(MAGIC, VERSION, HEADER_BYTES, ENTRY_BYTES, len(descriptors)) + body


def decode_table(blob, file_size):
    blob = bytes(blob)
    if len(blob) < HEADER_BYTES:
        raise ValueError("truncated tensor metadata header")
    magic, version, header_bytes, entry_bytes, count = HEADER.unpack_from(blob)
    if (
        magic != MAGIC
        or version != VERSION
        or header_bytes != HEADER_BYTES
        or entry_bytes != ENTRY_BYTES
    ):
        raise ValueError("unsupported tensor metadata header")
    if (
        count > (len(blob) - HEADER_BYTES) // ENTRY_BYTES
        or len(blob) != HEADER_BYTES + count * ENTRY_BYTES
    ):
        raise ValueError("tensor metadata table size mismatch")
    result = []
    for i in range(count):
        tensor_id, layer, dtype, layout, rank, d0, d1, offset, length = ENTRY.unpack_from(
            blob, HEADER_BYTES + i * ENTRY_BYTES
        )
        if rank not in (1, 2) or (rank == 1 and d1 != 0):
            raise ValueError("invalid tensor rank")
        dims = (d0,) if rank == 1 else (d0, d1)
        desc = TensorDescriptor(tensor_id, layer, dtype, layout, dims, offset, length)
        if (
            desc.tensor_id not in KNOWN_IDS
            or desc.layer != GLOBAL_LAYER
            and not 0 <= desc.layer < GLOBAL_LAYER
        ):
            raise ValueError("unknown tensor descriptor identity")
        if offset > file_size or length > file_size - offset:
            raise ValueError("tensor range exceeds file size")
        if expected_length(desc) != length:
            raise ValueError("tensor length does not match dimensions and layout")
        result.append(desc)
    keys = [(d.tensor_id, d.layer) for d in result]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate tensor descriptor")
    ranges = sorted((d.offset, d.offset + d.length) for d in result)
    if any(start < previous_end for (_, previous_end), (start, _) in zip(ranges, ranges[1:])):
        raise ValueError("tensor data ranges overlap")
    return tuple(result)
