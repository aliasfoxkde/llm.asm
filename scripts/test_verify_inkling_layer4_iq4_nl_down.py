#!/usr/bin/env python3
"""Tests for verify_inkling_layer4_iq4_nl_down constants."""

from __future__ import annotations

from verify_inkling_layer4_iq4_nl_down import (
    EXPERT_BYTES,
    INPUT_WIDTH,
    MAGIC,
    MODEL_SHA256,
    OUTPUT_WIDTH,
    ROUTE_COUNT,
    SOURCE_REVISION,
    UPSTREAM_TOLERANCE,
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


def test_magic_value() -> None:
    """MAGIC is the expected integer."""
    assert isinstance(MAGIC, int)
    assert MAGIC == 0x314E4C49


def test_dimensions() -> None:
    """Dimension constants are the expected integers."""
    assert isinstance(INPUT_WIDTH, int) and INPUT_WIDTH == 1152
    assert isinstance(OUTPUT_WIDTH, int) and OUTPUT_WIDTH == 2304
    assert isinstance(EXPERT_BYTES, int) and EXPERT_BYTES == 1_492_992
    assert isinstance(ROUTE_COUNT, int) and ROUTE_COUNT == 64


def test_tolerance() -> None:
    """UPSTREAM_TOLERANCE is the expected float."""
    assert isinstance(UPSTREAM_TOLERANCE, float)
    assert UPSTREAM_TOLERANCE == 1e-3
