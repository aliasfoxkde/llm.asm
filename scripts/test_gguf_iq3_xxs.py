#!/usr/bin/env python3
"""Tests for gguf_iq3_xxs constants and decode_iq3_xxs validation."""

from __future__ import annotations

import numpy as np
import pytest
from gguf_iq3_xxs import (
    BLOCK_BYTES,
    IQ3XXS_GRID,
    KMASK_IQ2XS,
    KSIGNS_IQ2XS,
    QK_K,
    decode_iq3_xxs,
)


def test_decode_iq3_xxs_rejects_non_positive_shape() -> None:
    """decode_iq3_xxs raises ValueError when a shape dimension is not positive."""
    with pytest.raises(ValueError, match="positive"):
        decode_iq3_xxs(bytes(BLOCK_BYTES), (0, 256))
    with pytest.raises(ValueError, match="positive"):
        decode_iq3_xxs(bytes(BLOCK_BYTES), (256, -1))


def test_decode_iq3_xxs_rejects_non_divisible_element_count() -> None:
    """decode_iq3_xxs raises ValueError when element count is not a multiple of QK_K."""
    with pytest.raises(ValueError, match="divisible by 256"):
        decode_iq3_xxs(bytes(BLOCK_BYTES), (255,))


def test_decode_iq3_xxs_rejects_wrong_payload_length() -> None:
    """decode_iq3_xxs raises ValueError when payload length mismatches block count."""
    with pytest.raises(ValueError, match="exactly 98 bytes"):
        decode_iq3_xxs(bytes(BLOCK_BYTES + 1), (256,))
    with pytest.raises(ValueError, match="exactly 196 bytes"):
        decode_iq3_xxs(bytes(BLOCK_BYTES), (512,))


def test_decode_iq3_xxs_zero_scale_block_decodes_to_zeros() -> None:
    """A block with a zero scale decodes to all zeros."""
    raw = bytearray(BLOCK_BYTES)
    raw[:2] = bytes.fromhex("0000")  # zero scale
    raw[2:66] = bytes(range(64))
    raw[66:98] = bytes(range(32))
    out = decode_iq3_xxs(bytes(raw), (256,))
    assert out.shape == (256,)
    assert np.all(out == 0.0)


def test_qk_k_value() -> None:
    """QK_K is the expected integer."""
    assert isinstance(QK_K, int)
    assert QK_K == 256


def test_block_bytes_value() -> None:
    """BLOCK_BYTES is the expected integer."""
    assert isinstance(BLOCK_BYTES, int)
    assert BLOCK_BYTES == 98


def test_iq3xxs_grid_structure() -> None:
    """IQ3XXS_GRID is a tuple of integers."""
    assert isinstance(IQ3XXS_GRID, tuple)
    assert len(IQ3XXS_GRID) > 0
    for value in IQ3XXS_GRID:
        assert isinstance(value, int)


def test_ksigns_iq2xs_structure() -> None:
    """KSIGNS_IQ2XS is a tuple of integers."""
    assert isinstance(KSIGNS_IQ2XS, tuple)
    assert len(KSIGNS_IQ2XS) > 0
    for value in KSIGNS_IQ2XS:
        assert isinstance(value, int)


def test_kmask_iq2xs_structure() -> None:
    """KMASK_IQ2XS is a tuple of integers."""
    assert isinstance(KMASK_IQ2XS, tuple)
    assert len(KMASK_IQ2XS) == 8
    for value in KMASK_IQ2XS:
        assert isinstance(value, int)
