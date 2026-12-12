#!/usr/bin/env python3
"""Small, source-compatible GGML Q8_K activation block packer for fixtures."""

from __future__ import annotations

import struct

import numpy as np

QK_K = 256
BLOCK_BYTES = 292  # f32 d, 256 int8 codes, sixteen int16 sums


def quantize_q8_k(activation: np.ndarray) -> bytes:
    values = np.asarray(activation, dtype=np.float32)
    if values.ndim != 1 or values.size == 0 or values.size % QK_K:
        raise ValueError("Q8_K activation must be a nonempty vector of complete 256-value blocks")
    if not np.isfinite(values).all():
        raise ValueError("Q8_K activation must contain only finite values")

    result = bytearray((values.size // QK_K) * BLOCK_BYTES)
    for block_index, first in enumerate(range(0, values.size, QK_K)):
        block = values[first : first + QK_K]
        absolute = np.abs(block)
        max_index = int(np.argmax(absolute))
        signed_max = np.float32(block[max_index])
        maximum = np.float32(absolute[max_index])
        offset = block_index * BLOCK_BYTES
        if maximum == 0:
            struct.pack_into("<f", result, offset, 0.0)
            result[offset + 4 : offset + BLOCK_BYTES - 32] = bytes(QK_K)
            result[offset + BLOCK_BYTES - 32 : offset + BLOCK_BYTES] = bytes(32)
            continue

        inverse_scale = np.float32(np.float32(-127.0) / signed_max)
        scale = np.float32(np.float32(1.0) / inverse_scale)
        codes = np.rint(block * inverse_scale).clip(-127, 127).astype(np.int8)
        struct.pack_into("<f", result, offset, float(scale))
        result[offset + 4 : offset + 4 + QK_K] = codes.tobytes()
        sums = codes.astype(np.int16).reshape(16, 16).sum(axis=1, dtype=np.int32).astype("<i2")
        result[offset + 4 + QK_K : offset + BLOCK_BYTES] = sums.tobytes()
    return bytes(result)


def dequantize_q8_k(blocks: bytes, width: int) -> np.ndarray:
    if width <= 0 or width % QK_K:
        raise ValueError("Q8_K width must be positive and divisible by 256")
    expected = width // QK_K * BLOCK_BYTES
    if len(blocks) != expected:
        raise ValueError(f"Q8_K payload must be exactly {expected} bytes")
    output = np.empty(width, dtype=np.float32)
    for block_index, first in enumerate(range(0, width, QK_K)):
        offset = block_index * BLOCK_BYTES
        scale = np.frombuffer(blocks, dtype="<f4", count=1, offset=offset)[0]
        codes = np.frombuffer(blocks, dtype=np.int8, count=QK_K, offset=offset + 4)
        output[first : first + QK_K] = codes.astype(np.float32) * np.float32(scale)
    return output
