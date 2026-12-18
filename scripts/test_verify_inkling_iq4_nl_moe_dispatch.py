#!/usr/bin/env python3
"""Tests for verify_inkling_iq4_nl_moe_dispatch constants."""

from __future__ import annotations

from verify_inkling_iq4_nl_moe_dispatch import (
    FINAL_REFERENCE_SHA256,
    SOURCE_CAPTURE_SHA256,
)


def test_final_reference_sha256_format() -> None:
    """FINAL_REFERENCE_SHA256 is a valid hex string."""
    assert isinstance(FINAL_REFERENCE_SHA256, str)
    assert len(FINAL_REFERENCE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in FINAL_REFERENCE_SHA256)


def test_source_capture_sha256_format() -> None:
    """SOURCE_CAPTURE_SHA256 is a valid hex string."""
    assert isinstance(SOURCE_CAPTURE_SHA256, str)
    assert len(SOURCE_CAPTURE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in SOURCE_CAPTURE_SHA256)
