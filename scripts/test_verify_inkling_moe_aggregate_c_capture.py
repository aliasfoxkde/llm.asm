#!/usr/bin/env python3
"""Tests for verify_inkling_moe_aggregate_c_capture constants."""

from __future__ import annotations

from verify_inkling_moe_aggregate_c_capture import P231_SHA256, P237_SHA256


def test_p237_sha256_format() -> None:
    """P237_SHA256 is a valid hex string."""
    assert isinstance(P237_SHA256, str)
    assert len(P237_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in P237_SHA256)


def test_p231_sha256_format() -> None:
    """P231_SHA256 is a valid hex string."""
    assert isinstance(P231_SHA256, str)
    assert len(P231_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in P231_SHA256)
