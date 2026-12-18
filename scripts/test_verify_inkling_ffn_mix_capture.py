#!/usr/bin/env python3
"""Tests for verify_inkling_ffn_mix_capture constants."""

from __future__ import annotations

from verify_inkling_ffn_mix_capture import (
    EMBEDDING,
    MODEL_SHA256,
    SOURCE_REVISION,
    STATE_COUNT,
    TOKENS,
    TOLERANCES,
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
    assert isinstance(STATE_COUNT, int) and STATE_COUNT > 0
    assert isinstance(TOKENS, int) and TOKENS > 0


def test_tolerances_structure() -> None:
    """TOLERANCES is a dict with expected keys."""
    assert isinstance(TOLERANCES, dict)
    assert "score" in TOLERANCES
    assert "probabilities" in TOLERANCES
    assert "mix_output" in TOLERANCES
    for key in ("score", "probabilities", "mix_output"):
        assert isinstance(TOLERANCES[key], float)
        assert TOLERANCES[key] > 0
