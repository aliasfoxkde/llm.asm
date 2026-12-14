#!/usr/bin/env python3
"""Decode source-pinned GGML IQ4_XS blocks; not a converter/runtime."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from gguf_iq4_nl import KVALUES_IQ4NL

QK_K = 256
BLOCK_BYTES = 136


def decode_iq4_xs(raw: bytes, shape: Sequence[int]) -> np.ndarray:
    dims = tuple(int(dim) for dim in shape)
    if not dims or any(dim <= 0 for dim in dims):
        raise ValueError("shape dimensions must be positive")
    count = math.prod(dims)
    if count % QK_K:
        raise ValueError("IQ4_XS element count must be divisible by 256")
    blocks = count // QK_K
    expected = blocks * BLOCK_BYTES
    if len(raw) != expected:
        raise ValueError(f"IQ4_XS payload must be exactly {expected} bytes, got {len(raw)}")
    packed = np.frombuffer(raw, dtype=np.uint8).reshape(blocks, BLOCK_BYTES)
    d = packed[:, :2].copy().view("<f2").reshape(blocks).astype(np.float32)
    scales_h = packed[:, 2].astype(np.uint16) | (packed[:, 3].astype(np.uint16) << 8)
    scales_l = packed[:, 4:8]
    qs = packed[:, 8:]
    out = np.empty((blocks, QK_K), dtype=np.float32)
    for ib in range(8):
        ls = ((scales_l[:, ib // 2] >> (4 * (ib % 2))) & 15) | (((scales_h >> (2 * ib)) & 3) << 4)
        dl = d * (ls.astype(np.float32) - np.float32(32))
        q = qs[:, ib * 16 : (ib + 1) * 16]
        out[:, ib * 32 : ib * 32 + 16] = dl[:, None] * KVALUES_IQ4NL[(q & 15).astype(np.intp)]
        out[:, ib * 32 + 16 : ib * 32 + 32] = dl[:, None] * KVALUES_IQ4NL[(q >> 4).astype(np.intp)]
    return out.reshape(dims)
