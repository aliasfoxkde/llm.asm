#!/usr/bin/env python3
"""Tests for gguf_iq2_s constants."""

from __future__ import annotations

from gguf_iq2_s import BLOCK_BYTES, IQ2S_GRID, KMASK_IQ2XS, QK_K


def test_qk_k_value() -> None:
    """QK_K is the expected integer."""
    assert isinstance(QK_K, int)
    assert QK_K == 256


def test_block_bytes_value() -> None:
    """BLOCK_BYTES is the expected integer."""
    assert isinstance(BLOCK_BYTES, int)
    assert BLOCK_BYTES == 82


def test_iq2s_grid_structure() -> None:
    """IQ2S_GRID is a tuple of integers."""
    assert isinstance(IQ2S_GRID, tuple)
    assert len(IQ2S_GRID) > 0
    for value in IQ2S_GRID:
        assert isinstance(value, int)


def test_kmask_iq2xs_structure() -> None:
    """KMASK_IQ2XS is a tuple of integers."""
    assert isinstance(KMASK_IQ2XS, tuple)
    assert len(KMASK_IQ2XS) == 8
    for value in KMASK_IQ2XS:
        assert isinstance(value, int)
