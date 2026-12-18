#!/usr/bin/env python3
"""Tests for verify_inkling_layer0_ffn_post_conv constants."""

from __future__ import annotations

from verify_inkling_layer0_ffn_post_conv import (
    MODEL_SHA256,
    MODEL_SOURCE_SHA256,
    SOURCE_FRAGMENTS,
    SOURCE_REVISION,
    STAGE_SHAPES,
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


def test_stage_shapes_structure() -> None:
    """STAGE_SHAPES is a dict with expected keys."""
    assert isinstance(STAGE_SHAPES, dict)
    assert len(STAGE_SHAPES) > 0
    for key, value in STAGE_SHAPES.items():
        assert isinstance(key, str)
        assert isinstance(value, tuple)


def test_source_fragments_structure() -> None:
    """SOURCE_FRAGMENTS is a tuple."""
    assert isinstance(SOURCE_FRAGMENTS, tuple)
    assert len(SOURCE_FRAGMENTS) > 0
