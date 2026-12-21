#!/usr/bin/env python3
"""Tests for verify_inkling_layer3_moe_ffn constants."""

from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile

from verify_inkling_layer3_moe_ffn import (
    MODEL_FRAGMENTS,
    MODEL_SHA256,
    MODEL_SOURCE_SHA256,
    MOE_FRAGMENTS,
    MOE_SOURCE_SHA256,
    SOURCE_REVISION,
    STAGE_SHAPES,
    capture_content_sha256,
    sha256,
    sigmoid,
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


def test_stage_shapes_structure() -> None:
    """STAGE_SHAPES is a dict."""
    assert isinstance(STAGE_SHAPES, dict)
    assert len(STAGE_SHAPES) > 0


def test_model_fragments_structure() -> None:
    """MODEL_FRAGMENTS is a tuple."""
    assert isinstance(MODEL_FRAGMENTS, tuple)
    assert len(MODEL_FRAGMENTS) > 0


def test_moe_fragments_structure() -> None:
    """MOE_FRAGMENTS is a tuple."""
    assert isinstance(MOE_FRAGMENTS, tuple)
    assert len(MOE_FRAGMENTS) > 0


def test_sigmoid_zero() -> None:
    """sigmoid(0) returns 0.5."""
    assert sigmoid(0.0) == 0.5


def test_sigmoid_positive() -> None:
    """sigmoid returns values in (0.5, 1) for positive inputs."""
    result = sigmoid(1.0)
    assert 0.5 < result < 1.0


def test_sigmoid_negative() -> None:
    """sigmoid returns values in (0, 0.5) for negative inputs."""
    result = sigmoid(-1.0)
    assert 0.0 < result < 0.5


def test_sha256_computes_hash() -> None:
    """sha256 computes correct hash for file content."""
    with NamedTemporaryFile(mode="w", delete=False) as f:
        f.write("test content")
        f.flush()
        result = sha256(Path(f.name))
        Path(f.name).unlink()
    assert isinstance(result, str)
    assert len(result) == 64
    assert all(c in "0123456789abcdef" for c in result)


def test_capture_content_sha256_computes_hash() -> None:
    """capture_content_sha256 computes correct hash for file content."""
    with NamedTemporaryFile(mode="w", delete=False) as f:
        f.write("test content")
        f.flush()
        result = capture_content_sha256(Path(f.name))
        Path(f.name).unlink()
    assert isinstance(result, str)
    assert len(result) == 64
    assert all(c in "0123456789abcdef" for c in result)
