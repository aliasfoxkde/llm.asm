#!/usr/bin/env python3
"""Tests for verify_inkling_ffn_conv_state_address constants."""

from __future__ import annotations

from verify_inkling_ffn_conv_state_address import (
    CHANNELS,
    ELEMENT_BYTES,
    FFN_CHANNELS,
    FFN_OFFSET,
    L_CACHE,
    MODEL_SHA256,
    ROW_BYTES,
    ROW_ELEMENTS,
    SOURCE_REVISION,
)


def test_model_sha256_format() -> None:
    """MODEL_SHA256 is a valid hex string."""
    assert isinstance(MODEL_SHA256, str)
    assert len(MODEL_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in MODEL_SHA256)


def test_source_revision_format() -> None:
    """SOURCE_REVISION is a valid hex string."""
    assert isinstance(SOURCE_REVISION, str)
    assert len(SOURCE_REVISION) == 40
    assert all(c in "0123456789abcdef" for c in SOURCE_REVISION)


def test_dimension_constants() -> None:
    """Dimension constants are positive integers."""
    assert isinstance(L_CACHE, int) and L_CACHE > 0
    assert isinstance(CHANNELS, int) and CHANNELS > 0
    assert isinstance(ELEMENT_BYTES, int) and ELEMENT_BYTES > 0
    assert isinstance(FFN_OFFSET, int) and FFN_OFFSET >= 0
    assert isinstance(FFN_CHANNELS, int) and FFN_CHANNELS > 0


def test_row_constants() -> None:
    """Row constants are positive integers."""
    assert isinstance(ROW_ELEMENTS, int) and ROW_ELEMENTS > 0
    assert isinstance(ROW_BYTES, int) and ROW_BYTES > 0
