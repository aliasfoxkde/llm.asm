#!/usr/bin/env python3
"""Tests for gguf_iq1_s constants."""

from __future__ import annotations

from gguf_iq1_s import BLOCK_BYTES, IQ1S_DELTA, IQ1S_GRID, QK_K


def test_qk_k_value() -> None:
    """QK_K is the expected integer."""
    assert isinstance(QK_K, int)
    assert QK_K == 256


def test_block_bytes_value() -> None:
    """BLOCK_BYTES is the expected integer."""
    assert isinstance(BLOCK_BYTES, int)
    assert BLOCK_BYTES == 50


def test_iq1s_delta_value() -> None:
    """IQ1S_DELTA is the expected float."""
    assert isinstance(IQ1S_DELTA, float)
    assert IQ1S_DELTA == 0.125


def test_iq1s_grid_structure() -> None:
    """IQ1S_GRID is a tuple of integers."""
    assert isinstance(IQ1S_GRID, tuple)
    assert len(IQ1S_GRID) > 0
    for value in IQ1S_GRID:
        assert isinstance(value, int)
