#!/usr/bin/env python3
"""Tests for verify_inkling_ffn_branch_harness constants."""

from __future__ import annotations

from verify_inkling_ffn_branch_harness import P244_SHA256


def test_p244_sha256_format() -> None:
    """P244_SHA256 is a valid hex string."""
    assert isinstance(P244_SHA256, str)
    assert len(P244_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in P244_SHA256)
