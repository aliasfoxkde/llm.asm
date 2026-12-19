#!/usr/bin/env python3
"""Tests for verify_inkling_layer4_bf16_projections constants."""

from __future__ import annotations

from verify_inkling_layer4_bf16_projections import (
    INPUT_WIDTH,
    MODEL_SHA256,
    PROJECTIONS,
    TOLERANCE,
)


def test_model_sha256_format() -> None:
    """MODEL_SHA256 is a valid hex string."""
    assert isinstance(MODEL_SHA256, str)
    assert len(MODEL_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in MODEL_SHA256)


def test_input_width_value() -> None:
    """INPUT_WIDTH is the expected integer."""
    assert isinstance(INPUT_WIDTH, int)
    assert INPUT_WIDTH == 2304


def test_projections_structure() -> None:
    """PROJECTIONS is a dict with expected keys."""
    assert isinstance(PROJECTIONS, dict)
    assert len(PROJECTIONS) > 0
    for key, value in PROJECTIONS.items():
        assert isinstance(key, str)
        assert isinstance(value, dict)
        assert "rows" in value
        assert "shape" in value


def test_tolerance_value() -> None:
    """TOLERANCE is the expected float."""
    assert isinstance(TOLERANCE, float)
    assert TOLERANCE == 2e-4
