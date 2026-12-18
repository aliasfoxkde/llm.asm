#!/usr/bin/env python3
"""Tests for verify_inkling_bf16_mapped_projection constants."""

from __future__ import annotations

from verify_inkling_bf16_mapped_projection import (
    CAPTURE_SHA256,
    CLIP_NAME,
    CLIP_SHA256,
    INPUT_WIDTH,
    MODEL_SHA256,
    OUTPUT_ROWS,
    OUTPUT_TOLERANCE,
    RCUR_TOLERANCE,
    ROOT,
    TENSOR_NAME,
    TOKEN_COUNT,
    WEIGHT_SHA256,
)


def test_root_path() -> None:
    """ROOT is a Path object."""
    assert isinstance(ROOT, type(ROOT.parent))


def test_sha256_constants() -> None:
    """All SHA256 constants are valid hex strings."""
    for sha in (MODEL_SHA256, CAPTURE_SHA256, WEIGHT_SHA256, CLIP_SHA256):
        assert isinstance(sha, str)
        assert len(sha) == 64
        assert all(c in "0123456789abcdef" for c in sha)


def test_name_constants() -> None:
    """Name constants are non-empty strings."""
    assert isinstance(TENSOR_NAME, str) and len(TENSOR_NAME) > 0
    assert isinstance(CLIP_NAME, str) and len(CLIP_NAME) > 0


def test_dimension_constants() -> None:
    """Dimension constants are positive integers."""
    assert isinstance(INPUT_WIDTH, int) and INPUT_WIDTH > 0
    assert isinstance(OUTPUT_ROWS, int) and OUTPUT_ROWS > 0
    assert isinstance(TOKEN_COUNT, int) and TOKEN_COUNT > 0


def test_tolerance_constants() -> None:
    """Tolerance constants are positive floats."""
    assert isinstance(OUTPUT_TOLERANCE, float) and OUTPUT_TOLERANCE > 0
    assert isinstance(RCUR_TOLERANCE, float) and RCUR_TOLERANCE > 0
