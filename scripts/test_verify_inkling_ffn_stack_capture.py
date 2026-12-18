#!/usr/bin/env python3
"""Tests for verify_inkling_ffn_stack_capture constants."""

from __future__ import annotations

from verify_inkling_ffn_stack_capture import (
    EMBEDDING,
    MODEL_SHA256,
    RMS_EPSILON,
    RMS_TOLERANCE,
    SOURCE_REVISION,
    STATE_COUNT,
    TOKENS,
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
    assert isinstance(EMBEDDING, int) and EMBEDDING > 0
    assert isinstance(TOKENS, int) and TOKENS > 0
    assert isinstance(STATE_COUNT, int) and STATE_COUNT > 0


def test_rms_constants() -> None:
    """RMS_EPSILON and RMS_TOLERANCE are the expected floats."""
    assert isinstance(RMS_EPSILON, float)
    assert RMS_EPSILON == 1e-6
    assert isinstance(RMS_TOLERANCE, float)
    assert RMS_TOLERANCE == 5e-4
