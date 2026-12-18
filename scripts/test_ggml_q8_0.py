#!/usr/bin/env python3
"""Tests for GGML Q8_0 quantization helpers."""

from __future__ import annotations

import numpy as np
import pytest
from ggml_q8_0 import BLOCK_BYTES, dequantize_q8_0, quantize_q8_0


def test_quantize_q8_0_empty_input() -> None:
    """quantize_q8_0 rejects empty input."""
    with pytest.raises(ValueError, match="positive multiple of 32"):
        quantize_q8_0(np.array([]))


def test_quantize_q8_0_invalid_length() -> None:
    """quantize_q8_0 rejects input with length not multiple of 32."""
    with pytest.raises(ValueError, match="positive multiple of 32"):
        quantize_q8_0(np.array([1.0] * 31))


def test_quantize_q8_0_non_finite_values() -> None:
    """quantize_q8_0 rejects non-finite values."""
    with pytest.raises(ValueError, match="finite values"):
        quantize_q8_0(np.array([1.0, np.nan] + [0.0] * 30))


def test_quantize_q8_0_single_block() -> None:
    """quantize_q8_0 correctly quantizes a single block of 32 values."""
    values = np.array([1.0] * 32, dtype=np.float32)
    result = quantize_q8_0(values)
    assert len(result) == BLOCK_BYTES
    # Scale should be 1.0/127.0
    scale = np.frombuffer(result[:2], dtype="<f2")[0]
    assert np.isclose(scale, np.float32(1.0 / 127.0), rtol=1e-3)


def test_quantize_q8_0_multiple_blocks() -> None:
    """quantize_q8_0 correctly quantizes multiple blocks."""
    values = np.array([1.0] * 64, dtype=np.float32)
    result = quantize_q8_0(values)
    assert len(result) == 2 * BLOCK_BYTES


def test_quantize_q8_0_all_zeros() -> None:
    """quantize_q8_0 handles all-zero input."""
    values = np.zeros(32, dtype=np.float32)
    result = quantize_q8_0(values)
    assert len(result) == BLOCK_BYTES
    # Scale should be 0.0
    scale = np.frombuffer(result[:2], dtype="<f2")[0]
    assert scale == 0.0


def test_quantize_q8_0_mixed_signs() -> None:
    """quantize_q8_0 handles mixed positive and negative values."""
    values = np.array([1.0, -1.0] * 16, dtype=np.float32)
    result = quantize_q8_0(values)
    assert len(result) == BLOCK_BYTES


def test_dequantize_q8_0_empty_input() -> None:
    """dequantize_q8_0 rejects empty input."""
    with pytest.raises(ValueError, match="positive multiple of 32"):
        dequantize_q8_0(b"", 0)


def test_dequantize_q8_0_invalid_element_count() -> None:
    """dequantize_q8_0 rejects element count not multiple of 32."""
    with pytest.raises(ValueError, match="positive multiple of 32"):
        dequantize_q8_0(b"\x00" * BLOCK_BYTES, 31)


def test_dequantize_q8_0_invalid_payload_length() -> None:
    """dequantize_q8_0 rejects payload with wrong length."""
    with pytest.raises(ValueError, match="must be exactly"):
        dequantize_q8_0(b"\x00" * (BLOCK_BYTES - 1), 32)


def test_dequantize_q8_0_single_block() -> None:
    """dequantize_q8_0 correctly dequantizes a single block."""
    # Create a simple quantized block: scale=1.0, all values=1
    scale = np.float32(1.0).astype("<f2")
    qs = np.ones(32, dtype=np.int8)
    payload = scale.tobytes() + qs.tobytes()

    result = dequantize_q8_0(payload, 32)
    assert result.shape == (32,)
    assert np.allclose(result, 1.0, atol=1e-3)


def test_dequantize_q8_0_multiple_blocks() -> None:
    """dequantize_q8_0 correctly dequantizes multiple blocks."""
    scale = np.float32(1.0).astype("<f2")
    qs = np.ones(32, dtype=np.int8)
    payload = (scale.tobytes() + qs.tobytes()) * 2

    result = dequantize_q8_0(payload, 64)
    assert result.shape == (64,)
    assert np.allclose(result, 1.0, atol=1e-3)


def test_quantize_dequantize_roundtrip() -> None:
    """quantize_q8_0 and dequantize_q8_0 roundtrip with acceptable error."""
    values = np.array([1.0, -1.0, 0.5, -0.5] * 8, dtype=np.float32)
    quantized = quantize_q8_0(values)
    reconstructed = dequantize_q8_0(quantized, 32)

    # Q8_0 has limited precision; check reasonable reconstruction
    assert np.allclose(reconstructed, values, atol=0.1)


def test_quantize_q8_0_extreme_values() -> None:
    """quantize_q8_0 handles extreme values."""
    values = np.array([1e6, -1e6] + [0.0] * 30, dtype=np.float32)
    result = quantize_q8_0(values)
    assert len(result) == BLOCK_BYTES


def test_quantize_q8_0_small_values() -> None:
    """quantize_q8_0 handles small values."""
    values = np.array([1e-6, -1e-6] + [0.0] * 30, dtype=np.float32)
    result = quantize_q8_0(values)
    assert len(result) == BLOCK_BYTES


def test_dequantize_q8_0_zero_scale() -> None:
    """dequantize_q8_0 handles zero scale correctly."""
    scale = np.float32(0.0).astype("<f2")
    qs = np.ones(32, dtype=np.int8)
    payload = scale.tobytes() + qs.tobytes()

    result = dequantize_q8_0(payload, 32)
    assert np.allclose(result, 0.0)
