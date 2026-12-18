#!/usr/bin/env python3
"""Tests for verify_inkling_iq4_nl_moe_multitoken_projection constants."""

from __future__ import annotations

from verify_inkling_iq4_nl_moe_multitoken_projection import (
    FINAL_REFERENCE_SHA256,
    PINNED_REVISION,
    SOURCE_CAPTURE_SHA256,
    TOLERANCE,
)


def test_pinned_revision_format() -> None:
    """PINNED_REVISION is a valid hex string."""
    assert isinstance(PINNED_REVISION, str)
    assert len(PINNED_REVISION) == 40
    assert all(c in "0123456789abcdef" for c in PINNED_REVISION)


def test_source_capture_sha256_format() -> None:
    """SOURCE_CAPTURE_SHA256 is a valid hex string."""
    assert isinstance(SOURCE_CAPTURE_SHA256, str)
    assert len(SOURCE_CAPTURE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in SOURCE_CAPTURE_SHA256)


def test_final_reference_sha256_format() -> None:
    """FINAL_REFERENCE_SHA256 is a valid hex string."""
    assert isinstance(FINAL_REFERENCE_SHA256, str)
    assert len(FINAL_REFERENCE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in FINAL_REFERENCE_SHA256)


def test_tolerance_value() -> None:
    """TOLERANCE is the expected float."""
    assert isinstance(TOLERANCE, float)
    assert TOLERANCE == 0.005
