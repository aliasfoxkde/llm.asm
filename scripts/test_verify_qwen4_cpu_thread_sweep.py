#!/usr/bin/env python3
"""Tests for verify_qwen4_cpu_thread_sweep constants."""

from __future__ import annotations

from verify_qwen4_cpu_thread_sweep import EXPECTED_MODEL_SHA256, THREAD_COUNTS


def test_thread_counts_structure() -> None:
    """THREAD_COUNTS is a tuple of integers."""
    assert isinstance(THREAD_COUNTS, tuple)
    assert len(THREAD_COUNTS) > 0
    for count in THREAD_COUNTS:
        assert isinstance(count, int)


def test_expected_model_sha256_format() -> None:
    """EXPECTED_MODEL_SHA256 is a valid hex string."""
    assert isinstance(EXPECTED_MODEL_SHA256, str)
    assert len(EXPECTED_MODEL_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in EXPECTED_MODEL_SHA256)
