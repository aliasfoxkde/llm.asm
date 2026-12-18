#!/usr/bin/env python3
"""Tests for verify_inkling_c_down_weighted_aggregate constants."""

from __future__ import annotations

from verify_inkling_c_down_weighted_aggregate import AGGREGATE_ATOL, P231_SHA256, P237_SHA256


def test_sha256_constants() -> None:
    """All SHA256 constants are valid hex strings."""
    for sha in (P237_SHA256, P231_SHA256):
        assert isinstance(sha, str)
        assert len(sha) == 64
        assert all(c in "0123456789abcdef" for c in sha)


def test_aggregate_atol_value() -> None:
    """AGGREGATE_ATOL is the expected float."""
    assert isinstance(AGGREGATE_ATOL, float)
    assert AGGREGATE_ATOL == 0.005
