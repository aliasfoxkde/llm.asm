#!/usr/bin/env python3
"""Tests for verify_p2_13i_t5500_refresh constants."""

from __future__ import annotations

from pathlib import Path

from verify_p2_13i_t5500_refresh import (
    EXPECTED_TOKENS,
    GPU_UUID,
    MODEL_SHA256,
    ROOT,
)


def test_model_sha256_format() -> None:
    """MODEL_SHA256 is a valid hex string."""
    assert isinstance(MODEL_SHA256, str)
    assert len(MODEL_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in MODEL_SHA256)


def test_gpu_uuid_format() -> None:
    """GPU_UUID is a valid UUID string."""
    assert isinstance(GPU_UUID, str)
    assert GPU_UUID.startswith("GPU-")


def test_expected_tokens_format() -> None:
    """EXPECTED_TOKENS is a comma-separated string."""
    assert isinstance(EXPECTED_TOKENS, str)
    assert "," in EXPECTED_TOKENS


def test_root_path() -> None:
    """ROOT is a Path."""
    assert isinstance(ROOT, Path)
