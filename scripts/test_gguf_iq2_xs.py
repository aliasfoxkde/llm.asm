#!/usr/bin/env python3
"""Tests for gguf_iq2_xs constants."""

from __future__ import annotations

from gguf_iq2_xs import BLOCK_BYTES, IQ2XS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS, QK_K


def test_qk_k_value() -> None:
    """QK_K is the expected integer."""
    assert isinstance(QK_K, int)
    assert QK_K == 256


def test_block_bytes_value() -> None:
    """BLOCK_BYTES is the expected integer."""
    assert isinstance(BLOCK_BYTES, int)
    assert BLOCK_BYTES == 74


def test_iq2xs_grid_structure() -> None:
    """IQ2XS_GRID is a tuple of integers."""
    assert isinstance(IQ2XS_GRID, tuple)
    assert len(IQ2XS_GRID) > 0
    for value in IQ2XS_GRID:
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
