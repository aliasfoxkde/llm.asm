#!/usr/bin/env python3
"""Tests for verify_inkling_layer2_moe_ffn constants."""

from __future__ import annotations

from verify_inkling_layer2_moe_ffn import (
    MODEL_FRAGMENTS,
    MODEL_SHA256,
    MODEL_SOURCE_SHA256,
    MOE_FRAGMENTS,
    MOE_SOURCE_SHA256,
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


def test_moe_source_sha256_format() -> None:
    """MOE_SOURCE_SHA256 is a valid hex string."""
    assert isinstance(MOE_SOURCE_SHA256, str)
    assert len(MOE_SOURCE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in MOE_SOURCE_SHA256)


def test_stage_shapes_structure() -> None:
    """STAGE_SHAPES is a dict."""
    assert isinstance(STAGE_SHAPES, dict)
    assert len(STAGE_SHAPES) > 0


def test_model_fragments_structure() -> None:
    """MODEL_FRAGMENTS is a tuple."""
    assert isinstance(MODEL_FRAGMENTS, tuple)
    assert len(MODEL_FRAGMENTS) > 0


def test_moe_fragments_structure() -> None:
    """MOE_FRAGMENTS is a tuple."""
    assert isinstance(MOE_FRAGMENTS, tuple)
    assert len(MOE_FRAGMENTS) > 0
