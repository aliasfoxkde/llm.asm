#!/usr/bin/env python3
"""Decode GGML IQ4_NL blocks to float32 without reading or converting GGUF files."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

QK4_NL = 32
BLOCK_BYTES = 18  # fp16 scale + 16 packed low/high nibbles
KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.int8,
)


def decode_iq4_nl(raw: bytes, shape: Sequence[int]) -> np.ndarray:
    """Decode little-endian IQ4_NL blocks and return float32 values in row-major order."""
    dims = tuple(int(dim) for dim in shape)
    if not dims or any(dim <= 0 for dim in dims):
        raise ValueError("shape dimensions must be positive")
    count = math.prod(dims)
    if count % QK4_NL:
        raise ValueError("IQ4_NL element count must be divisible by 32")
    blocks = count // QK4_NL
    expected = blocks * BLOCK_BYTES
    if len(raw) != expected:
        raise ValueError(f"IQ4_NL payload must be exactly {expected} bytes, got {len(raw)}")

    packed = np.frombuffer(raw, dtype=np.uint8).reshape(blocks, BLOCK_BYTES)
    scales = packed[:, :2].copy().view("<f2").reshape(blocks).astype(np.float32)
    qs = packed[:, 2:]
    values = np.empty((blocks, QK4_NL), dtype=np.float32)
    values[:, :16] = KVALUES_IQ4NL[(qs & 0x0F).astype(np.intp)]
    values[:, 16:] = KVALUES_IQ4NL[(qs >> 4).astype(np.intp)]
    values *= scales[:, None]
    return values.reshape(dims)
