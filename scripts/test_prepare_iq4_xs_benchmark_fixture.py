#!/usr/bin/env python3
"""Tests for prepare_iq4_xs_benchmark_fixture constants."""

from __future__ import annotations

from prepare_iq4_xs_benchmark_fixture import EXPECTED_WEIGHT_SHA256


def test_expected_weight_sha256_format() -> None:
    """EXPECTED_WEIGHT_SHA256 is a valid hex string."""
    assert isinstance(EXPECTED_WEIGHT_SHA256, str)
    assert len(EXPECTED_WEIGHT_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in EXPECTED_WEIGHT_SHA256)
