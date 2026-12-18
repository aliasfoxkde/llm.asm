#!/usr/bin/env python3
"""Tests for verify_inkling_control_projection_capture constants."""

from __future__ import annotations

from verify_inkling_control_projection_capture import EXPECTED, MODEL_SHA256, SOURCE_REVISION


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


def test_expected_structure() -> None:
    """EXPECTED is a dict."""
    assert isinstance(EXPECTED, dict)
    assert len(EXPECTED) > 0
