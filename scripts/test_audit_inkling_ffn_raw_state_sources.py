#!/usr/bin/env python3
"""Tests for audit_inkling_ffn_raw_state_sources constants."""

from __future__ import annotations

from audit_inkling_ffn_raw_state_sources import (
    ANCHORS,
    MODEL_SHA256,
    P293_VALIDATION_SHA256,
    RAW_CAPTURE_SHA256,
    SOURCE_REVISION,
)


def test_source_revision_format() -> None:
    """SOURCE_REVISION is a valid git revision string."""
    assert len(SOURCE_REVISION) == 40
    assert all(c in "0123456789abcdef" for c in SOURCE_REVISION)


def test_model_sha256_format() -> None:
    """MODEL_SHA256 is a valid hex string."""
    assert len(MODEL_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in MODEL_SHA256)


def test_raw_capture_sha256_format() -> None:
    """RAW_CAPTURE_SHA256 is a valid hex string."""
    assert len(RAW_CAPTURE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in RAW_CAPTURE_SHA256)


def test_p293_validation_sha256_format() -> None:
    """P293_VALIDATION_SHA256 is a valid hex string."""
    assert len(P293_VALIDATION_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in P293_VALIDATION_SHA256)


def test_anchors_structure() -> None:
    """ANCHORS is a dict with expected structure."""
    assert isinstance(ANCHORS, dict)
    assert "src/models/inkling2.cpp" in ANCHORS
    anchors = ANCHORS["src/models/inkling2.cpp"]
    assert isinstance(anchors, tuple)
    assert len(anchors) > 0
    for anchor in anchors:
        assert isinstance(anchor, str)
        assert len(anchor) > 0
