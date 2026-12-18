#!/usr/bin/env python3
"""Tests for benchmark_inkling_bf16_projection_batch_sizes constants."""

from __future__ import annotations

from benchmark_inkling_bf16_projection_batch_sizes import (
    CAPTURE_SHA256,
    MODEL_SHA256,
    WEIGHT_SHA256,
)


def test_model_sha256_format() -> None:
    """MODEL_SHA256 is a valid hex string."""
    assert len(MODEL_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in MODEL_SHA256)


def test_capture_sha256_format() -> None:
    """CAPTURE_SHA256 is a valid hex string."""
    assert len(CAPTURE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in CAPTURE_SHA256)


def test_weight_sha256_format() -> None:
    """WEIGHT_SHA256 is a valid hex string."""
    assert len(WEIGHT_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in WEIGHT_SHA256)
