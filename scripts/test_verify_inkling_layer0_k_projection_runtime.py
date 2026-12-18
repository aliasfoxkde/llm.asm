#!/usr/bin/env python3
"""Tests for verify_inkling_layer0_k_projection_runtime constants."""

from __future__ import annotations

from verify_inkling_layer0_k_projection_runtime import (
    Q5_BLOCK_BYTES,
    Q8_BLOCK_BYTES,
    ROWS,
    TOKENS,
    TOLERANCE,
    WEIGHT_SHA256,
    WIDTH,
)


def test_rows_value() -> None:
    """ROWS is the expected integer."""
    assert isinstance(ROWS, int)
    assert ROWS == 1024


def test_width_value() -> None:
    """WIDTH is the expected integer."""
    assert isinstance(WIDTH, int)
    assert WIDTH == 2304


def test_tokens_value() -> None:
    """TOKENS is the expected integer."""
    assert isinstance(TOKENS, int)
    assert TOKENS == 8


def test_q5_block_bytes_value() -> None:
    """Q5_BLOCK_BYTES is the expected integer."""
    assert isinstance(Q5_BLOCK_BYTES, int)
    assert Q5_BLOCK_BYTES == 176


def test_q8_block_bytes_value() -> None:
    """Q8_BLOCK_BYTES is the expected integer."""
    assert isinstance(Q8_BLOCK_BYTES, int)
    assert Q8_BLOCK_BYTES == 292


def test_weight_sha256_format() -> None:
    """WEIGHT_SHA256 is a valid hex string."""
    assert isinstance(WEIGHT_SHA256, str)
    assert len(WEIGHT_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in WEIGHT_SHA256)


def test_tolerance_value() -> None:
    """TOLERANCE is the expected float."""
    assert isinstance(TOLERANCE, float)
    assert TOLERANCE == 0.005
