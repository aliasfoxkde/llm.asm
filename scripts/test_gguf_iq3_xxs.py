#!/usr/bin/env python3
"""Tests for gguf_iq3_xxs constants."""

from __future__ import annotations

from gguf_iq3_xxs import BLOCK_BYTES, IQ3XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS, QK_K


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
