#!/usr/bin/env python3
"""Tests for verify_inkling_layer0_relative_projection constants and read_capture_values."""

from __future__ import annotations

import numpy as np
from verify_inkling_layer0_relative_projection import (
    CAPTURE_SHA256,
    CLIP_TOLERANCE,
    MODEL_SHA256,
    PROJECTION_TOLERANCE,
    read_capture_values,
)


def test_read_capture_values_parses_hex_floats() -> None:
    """read_capture_values parses comma-separated hex floats into float32 array."""
    item = {"values_hex": "0x1.0p+0,0x1.8p+0,0x1.4p+0"}
    result = read_capture_values(item)
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.float32
    assert len(result) == 3
    assert result[0] == 1.0
    assert result[1] == 1.5
    assert result[2] == 1.25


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


def test_projection_tolerance_value() -> None:
    """PROJECTION_TOLERANCE is the expected float."""
    assert isinstance(PROJECTION_TOLERANCE, float)
    assert PROJECTION_TOLERANCE == 2e-4


def test_clip_tolerance_value() -> None:
    """CLIP_TOLERANCE is the expected float."""
    assert isinstance(CLIP_TOLERANCE, float)
    assert CLIP_TOLERANCE == 5e-5
