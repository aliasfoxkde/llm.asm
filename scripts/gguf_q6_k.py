#!/usr/bin/env python3
"""Decode GGML Q6_K blocks to float32 without parsing or converting GGUF files."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

QK_K = 256
BLOCK_BYTES = 210  # 128 low-nibble bytes + 64 high-bit bytes + 16 int8 scales + fp16 d


def decode_q6_k(raw: bytes, shape: Sequence[int]) -> np.ndarray:
    """Decode little-endian Q6_K super-blocks and return row-major float32 values."""
    dims = tuple(int(dim) for dim in shape)
    if not dims or any(dim <= 0 for dim in dims):
        raise ValueError("shape dimensions must be positive")
    count = math.prod(dims)
    if count % QK_K:
        raise ValueError("Q6_K element count must be divisible by 256")
    nblocks = count // QK_K
    expected = nblocks * BLOCK_BYTES
    if len(raw) != expected:
        raise ValueError(f"Q6_K payload must be exactly {expected} bytes, got {len(raw)}")

    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(nblocks, BLOCK_BYTES)
    low = blocks[:, :128]
    high = blocks[:, 128:192]
    scales = blocks[:, 192:208].copy().view(np.int8).reshape(nblocks, 16)
    d = blocks[:, 208:210].copy().view("<f2").reshape(nblocks).astype(np.float32)
    values = np.empty((nblocks, QK_K), dtype=np.float32)
    ln = np.arange(32)
    for half in range(2):
        ql = low[:, half * 64 : (half + 1) * 64]
        qh = high[:, half * 32 : (half + 1) * 32]
        sc = scales[:, half * 8 : (half + 1) * 8]
        iscale = ln // 16
        q1 = ((ql[:, :32] & 0x0F) | ((qh & 0x03) << 4)).astype(np.int16) - 32
        q2 = ((ql[:, 32:] & 0x0F) | (((qh >> 2) & 0x03) << 4)).astype(np.int16) - 32
        q3 = ((ql[:, :32] >> 4) | (((qh >> 4) & 0x03) << 4)).astype(np.int16) - 32
        q4 = ((ql[:, 32:] >> 4) | (((qh >> 6) & 0x03) << 4)).astype(np.int16) - 32
        for idx, q in enumerate((q1, q2, q3, q4)):
            scale_index = iscale + idx * 2
            factor = d[:, None] * sc[:, scale_index].astype(np.float32)
            values[:, half * 128 + idx * 32 : half * 128 + (idx + 1) * 32] = factor * q.astype(
                np.float32
            )
    return values.reshape(dims)
