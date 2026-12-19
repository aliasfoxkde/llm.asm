#!/usr/bin/env python3
"""Tests for verify_inkling_layer3_ffn_mix constants."""

from __future__ import annotations

from verify_inkling_layer3_ffn_mix import (
    MODEL_SHA256,
    MODEL_SOURCE_SHA256,
    SHAPES,
    SOURCE_FRAGMENTS,
    SOURCE_REVISION,
    TOKENS,
    WIDTH,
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


def test_model_source_sha256_format() -> None:
    """MODEL_SOURCE_SHA256 is a valid hex string."""
    assert isinstance(MODEL_SOURCE_SHA256, str)
    assert len(MODEL_SOURCE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in MODEL_SOURCE_SHA256)


def test_width_value() -> None:
    """WIDTH is the expected integer."""
    assert isinstance(WIDTH, int)
    assert WIDTH == 2304


def test_tokens_value() -> None:
    """TOKENS is the expected integer."""
    assert isinstance(TOKENS, int)
    assert TOKENS == 8


def test_shapes_structure() -> None:
    """SHAPES is a dict."""
    assert isinstance(SHAPES, dict)
    assert len(SHAPES) > 0


def test_source_fragments_structure() -> None:
    """SOURCE_FRAGMENTS is a tuple."""
    assert isinstance(SOURCE_FRAGMENTS, tuple)
    assert len(SOURCE_FRAGMENTS) > 0
