#!/usr/bin/env python3
"""Decode GGML Q5_K blocks to float32 without parsing or converting GGUF files."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

QK_K = 256
BLOCK_BYTES = 176  # fp16 d/min, 12 packed scale/min bytes, 32 high-bit bytes, 128 low-nibble bytes


def _scale_min(scales: np.ndarray, index: int) -> tuple[np.ndarray, np.ndarray]:
    if index < 4:
        return scales[:, index] & 63, scales[:, index + 4] & 63
    return (
        (scales[:, index + 4] & 0x0F) | ((scales[:, index - 4] >> 6) << 4),
        (scales[:, index + 4] >> 4) | ((scales[:, index] >> 6) << 4),
    )


def decode_q5_k(raw: bytes, shape: Sequence[int]) -> np.ndarray:
    """Decode little-endian Q5_K super-blocks and return row-major float32 values."""
    dims = tuple(int(dim) for dim in shape)
    if not dims or any(dim <= 0 for dim in dims):
        raise ValueError("shape dimensions must be positive")
    count = math.prod(dims)
    if count % QK_K:
        raise ValueError("Q5_K element count must be divisible by 256")
    nblocks = count // QK_K
    expected = nblocks * BLOCK_BYTES
    if len(raw) != expected:
        raise ValueError(f"Q5_K payload must be exactly {expected} bytes, got {len(raw)}")

    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(nblocks, BLOCK_BYTES)
    d = blocks[:, :2].copy().view("<f2").reshape(nblocks).astype(np.float32)
    dmin = blocks[:, 2:4].copy().view("<f2").reshape(nblocks).astype(np.float32)
    scales = blocks[:, 4:16]
    high = blocks[:, 16:48]
    low = blocks[:, 48:].reshape(nblocks, 4, 32)
    values = np.empty((nblocks, QK_K), dtype=np.float32)
    for pair in range(4):
        scale0, min0 = _scale_min(scales, pair * 2)
        scale1, min1 = _scale_min(scales, pair * 2 + 1)
        q = low[:, pair]
        high0 = ((high & (1 << (2 * pair))) != 0).astype(np.float32) * 16
        high1 = ((high & (2 << (2 * pair))) != 0).astype(np.float32) * 16
        d1 = d * scale0.astype(np.float32)
        m1 = dmin * min0.astype(np.float32)
        d2 = d * scale1.astype(np.float32)
        m2 = dmin * min1.astype(np.float32)
        out = values[:, pair * 64 : (pair + 1) * 64]
        out[:, :32] = d1[:, None] * ((q & 0x0F).astype(np.float32) + high0) - m1[:, None]
        out[:, 32:] = d2[:, None] * ((q >> 4).astype(np.float32) + high1) - m2[:, None]
    return values.reshape(dims)
