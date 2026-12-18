#!/usr/bin/env python3
"""Tests for verify_inkling_layer0_attention_capture constants."""

from __future__ import annotations

from verify_inkling_layer0_attention_capture import (
    EXPECTED_FINITE,
    EXPECTED_SHAPES,
    MODEL_SHA256,
    SOURCE_FILE_SHA256,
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


def test_source_file_sha256_format() -> None:
    """SOURCE_FILE_SHA256 is a valid hex string."""
    assert isinstance(SOURCE_FILE_SHA256, str)
    assert len(SOURCE_FILE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in SOURCE_FILE_SHA256)


def test_expected_shapes_structure() -> None:
    """EXPECTED_SHAPES is a dict with expected keys."""
    assert isinstance(EXPECTED_SHAPES, dict)
    assert len(EXPECTED_SHAPES) > 0
    for key, value in EXPECTED_SHAPES.items():
        assert isinstance(key, str)
        assert isinstance(value, tuple)
        assert len(value) == 3


def test_expected_finite_structure() -> None:
    """EXPECTED_FINITE is a dict."""
    assert isinstance(EXPECTED_FINITE, dict)
