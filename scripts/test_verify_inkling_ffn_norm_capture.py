#!/usr/bin/env python3
"""Tests for verify_inkling_ffn_norm_capture constants."""

from __future__ import annotations

from verify_inkling_ffn_norm_capture import (
    ELEMENTS,
    EMBEDDING,
    EPSILON,
    MODEL_SHA256,
    SLOTS,
    SOURCE_REVISION,
    TOKENS,
    TOLERANCE,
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


def test_slots_structure() -> None:
    """SLOTS is a tuple of strings."""
    assert isinstance(SLOTS, tuple)
    assert len(SLOTS) == 3
    for slot in SLOTS:
        assert isinstance(slot, str)


def test_dimension_constants() -> None:
    """Dimension constants are positive integers."""
    assert isinstance(EMBEDDING, int) and EMBEDDING > 0
    assert isinstance(TOKENS, int) and TOKENS > 0
    assert isinstance(ELEMENTS, int) and ELEMENTS > 0


def test_epsilon_value() -> None:
    """EPSILON is the expected float."""
    assert isinstance(EPSILON, float)
    assert EPSILON == 1e-6


def test_tolerance_value() -> None:
    """TOLERANCE is the expected float."""
    assert isinstance(TOLERANCE, float)
    assert TOLERANCE == 5e-4
