#!/usr/bin/env python3
"""Tests for verify_inkling_layer0_relative_projection_runtime constants."""

from __future__ import annotations

from verify_inkling_layer0_relative_projection_runtime import (
    CAPTURE_SHA256,
    CLIP_SHA256,
    CLIP_TOLERANCE,
    MODEL_SHA256,
    PROJECTION_TOLERANCE,
    WEIGHT_SHA256,
    float_values,
)


def test_model_sha256_format() -> None:
    """MODEL_SHA256 is a valid hex string."""
    assert isinstance(MODEL_SHA256, str)
    assert len(MODEL_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in MODEL_SHA256)


def test_capture_sha256_format() -> None:
    """CAPTURE_SHA256 is a valid hex string."""
    assert isinstance(CAPTURE_SHA256, str)
    assert len(CAPTURE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in CAPTURE_SHA256)


def test_weight_sha256_format() -> None:
    """WEIGHT_SHA256 is a valid hex string."""
    assert isinstance(WEIGHT_SHA256, str)
    assert len(WEIGHT_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in WEIGHT_SHA256)


def test_clip_sha256_format() -> None:
    """CLIP_SHA256 is a valid hex string."""
    assert isinstance(CLIP_SHA256, str)
    assert len(CLIP_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in CLIP_SHA256)


def test_projection_tolerance_value() -> None:
    """PROJECTION_TOLERANCE is the expected float."""
    assert isinstance(PROJECTION_TOLERANCE, float)
    assert PROJECTION_TOLERANCE == 2e-4


def test_clip_tolerance_value() -> None:
    """CLIP_TOLERANCE is the expected float."""
    assert isinstance(CLIP_TOLERANCE, float)
    assert CLIP_TOLERANCE > 0


def test_float_values_parses_hex() -> None:
    """float_values parses hex float values into numpy array."""
    record = {"values_hex": "0x1.0p+0,0x1.0p+1,0x1.8p+1"}
    result = float_values(record)
    assert len(result) == 3
    assert result.dtype == "float32"
    assert abs(result[0] - 1.0) < 1e-6
    assert abs(result[1] - 2.0) < 1e-6
    assert abs(result[2] - 3.0) < 1e-6
