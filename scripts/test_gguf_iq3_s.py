#!/usr/bin/env python3
"""Tests for gguf_iq3_s constants."""

from __future__ import annotations

from gguf_iq3_s import BLOCK_BYTES, IQ3S_GRID, QK_K


def test_qk_k_value() -> None:
    """QK_K is the expected integer."""
    assert isinstance(QK_K, int)
    assert QK_K == 256


def test_block_bytes_value() -> None:
    """BLOCK_BYTES is the expected integer."""
    assert isinstance(BLOCK_BYTES, int)
    assert BLOCK_BYTES == 110


def test_iq3s_grid_structure() -> None:
    """IQ3S_GRID is a tuple of integers."""
    assert isinstance(IQ3S_GRID, tuple)
    assert len(IQ3S_GRID) > 0
    for value in IQ3S_GRID:
        assert isinstance(value, int)
