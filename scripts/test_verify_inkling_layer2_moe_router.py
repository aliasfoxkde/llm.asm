#!/usr/bin/env python3
"""Tests for verify_inkling_layer2_moe_router constants."""

from __future__ import annotations

from verify_inkling_layer2_moe_router import (
    MODEL_SHA256,
    MODEL_SOURCE_FRAGMENTS,
    MODEL_SOURCE_SHA256,
    MOE_SOURCE_FRAGMENTS,
    MOE_SOURCE_SHA256,
    REQUIRED_STAGES,
    SOURCE_REVISION,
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


def test_required_stages_structure() -> None:
    """REQUIRED_STAGES is a dict."""
    assert isinstance(REQUIRED_STAGES, dict)
    assert len(REQUIRED_STAGES) > 0


def test_moe_source_fragments_structure() -> None:
    """MOE_SOURCE_FRAGMENTS is a tuple."""
    assert isinstance(MOE_SOURCE_FRAGMENTS, tuple)
    assert len(MOE_SOURCE_FRAGMENTS) > 0


def test_model_source_fragments_structure() -> None:
    """MODEL_SOURCE_FRAGMENTS is a tuple."""
    assert isinstance(MODEL_SOURCE_FRAGMENTS, tuple)
    assert len(MODEL_SOURCE_FRAGMENTS) > 0
