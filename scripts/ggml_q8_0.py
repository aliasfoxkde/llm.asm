#!/usr/bin/env python3
"""Pinned GGML Q8_0 activation block packing and decoding helpers."""

from __future__ import annotations

import numpy as np

QK8_0 = 32
BLOCK_BYTES = 34


def quantize_q8_0(values: np.ndarray) -> bytes:
    x = np.asarray(values, dtype=np.float32).reshape(-1)
    if x.size == 0 or x.size % QK8_0:
        raise ValueError("Q8_0 input length must be a positive multiple of 32")
    if not np.isfinite(x).all():
        raise ValueError("Q8_0 input must contain only finite values")
    blocks = x.reshape(-1, QK8_0)
    output = bytearray()
    for block in blocks:
        amax = np.float32(np.max(np.abs(block)))
        d = np.float32(amax / np.float32(127.0))
        inv = np.float32(0.0) if d == 0 else np.float32(np.float32(1.0) / d)
        scaled = (block * inv).astype(np.float32)
        rounded = np.where(
            scaled >= 0, np.floor(scaled + np.float32(0.5)), np.ceil(scaled - np.float32(0.5))
        ).astype(np.int16)
        np.clip(rounded, -127, 127, out=rounded)
        output.extend(np.asarray([d], dtype="<f2").tobytes())
        output.extend(rounded.astype(np.int8).tobytes())
    return bytes(output)


def dequantize_q8_0(blocks: bytes, elements: int) -> np.ndarray:
    if elements <= 0 or elements % QK8_0:
        raise ValueError("Q8_0 element count must be a positive multiple of 32")
    expected = elements // QK8_0 * BLOCK_BYTES
    if len(blocks) != expected:
        raise ValueError(f"Q8_0 payload must be exactly {expected} bytes")
    data = np.frombuffer(blocks, dtype=np.uint8).reshape(-1, BLOCK_BYTES)
    scales = data[:, :2].copy().view("<f2").reshape(-1).astype(np.float32)
    qs = data[:, 2:].copy().view(np.int8).astype(np.float32)
    return np.asarray((qs * scales[:, None]).reshape(-1))
