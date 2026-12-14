#!/usr/bin/env python3
"""Readable, dependency-free reference implementation of GGML Q4_0 blocks."""

import math
import struct

BLOCK_VALUES = 32
BLOCK_BYTES = 18


def _f32(value):
    try:
        return struct.unpack("<f", struct.pack("<f", float(value)))[0]
    except (OverflowError, struct.error, TypeError, ValueError) as exc:
        raise ValueError("value cannot be represented as float32") from exc


def quantize_q4_0(values):
    """Quantize a flat sequence whose length is divisible by 32."""
    values = list(values)
    if len(values) % BLOCK_VALUES:
        raise ValueError("Q4_0 input length must be divisible by 32")
    output = bytearray()
    for offset in range(0, len(values), BLOCK_VALUES):
        block = [_f32(v) for v in values[offset : offset + BLOCK_VALUES]]
        if not all(math.isfinite(v) for v in block):
            raise ValueError("Q4_0 input values must be finite")
        maximum = 0.0
        signed_max = 0.0
        for value in block:
            if abs(value) > maximum:
                maximum = abs(value)
                signed_max = value
        scale = _f32(signed_max / -8.0)
        inverse = _f32(1.0 / scale) if scale != 0.0 else 0.0
        try:
            output.extend(struct.pack("<e", scale))
        except (OverflowError, struct.error) as exc:
            raise ValueError("Q4_0 scale cannot be represented as float16") from exc
        for index in range(16):
            first = _f32(_f32(block[index] * inverse) + 8.5)
            second = _f32(_f32(block[index + 16] * inverse) + 8.5)
            low = min(15, int(first))
            high = min(15, int(second))
            output.append(low | (high << 4))
    return bytes(output)


def dequantize_q4_0(packed):
    """Decode consecutive 18-byte Q4_0 blocks to float32-valued Python floats."""
    packed = bytes(packed)
    if len(packed) % BLOCK_BYTES:
        raise ValueError("Q4_0 packed length must be divisible by 18")
    values = []
    for offset in range(0, len(packed), BLOCK_BYTES):
        scale = struct.unpack_from("<e", packed, offset)[0]
        block = packed[offset + 2 : offset + BLOCK_BYTES]
        for _index, byte in enumerate(block):
            low = (byte & 0x0F) - 8
            high = (byte >> 4) - 8
            values.append(_f32(low * scale))
            values.append(_f32(high * scale))
    # Packed order interleaves the first and second 16-value halves. Restore row order.
    restored = []
    for offset in range(0, len(values), BLOCK_VALUES):
        interleaved = values[offset : offset + BLOCK_VALUES]
        restored.extend(interleaved[0::2])
        restored.extend(interleaved[1::2])
    return restored
