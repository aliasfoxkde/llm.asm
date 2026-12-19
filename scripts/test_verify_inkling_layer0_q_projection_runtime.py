#!/usr/bin/env python3
"""Tests for verify_inkling_layer0_q_projection_runtime constants."""

from __future__ import annotations

from verify_inkling_layer0_q_projection_runtime import (
    Q4_BLOCK_BYTES,
    Q4_PAYLOAD_SHA256,
    Q8_BLOCK_BYTES,
    ROWS,
    TOKENS,
    TOLERANCE,
    WIDTH,
)


def test_q4_block_bytes_value() -> None:
    """Q4_BLOCK_BYTES is the expected integer."""
    assert isinstance(Q4_BLOCK_BYTES, int)
    assert Q4_BLOCK_BYTES == 144


def test_q8_block_bytes_value() -> None:
    """Q8_BLOCK_BYTES is the expected integer."""
    assert isinstance(Q8_BLOCK_BYTES, int)
    assert Q8_BLOCK_BYTES == 292


def test_rows_value() -> None:
    """ROWS is the expected integer."""
    assert isinstance(ROWS, int)
    assert ROWS == 3072


def test_width_value() -> None:
    """WIDTH is the expected integer."""
    assert isinstance(WIDTH, int)
    assert WIDTH == 2304


def test_tokens_value() -> None:
    """TOKENS is the expected integer."""
    assert isinstance(TOKENS, int)
    assert TOKENS == 8


def test_tolerance_value() -> None:
    """TOLERANCE is the expected float."""
    assert isinstance(TOLERANCE, float)
    assert TOLERANCE == 0.005


def test_q4_payload_sha256_format() -> None:
    """Q4_PAYLOAD_SHA256 is a valid hex string."""
    assert isinstance(Q4_PAYLOAD_SHA256, str)
    assert len(Q4_PAYLOAD_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in Q4_PAYLOAD_SHA256)
