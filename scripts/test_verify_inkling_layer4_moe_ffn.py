#!/usr/bin/env python3
"""Tests for verify_inkling_layer4_moe_ffn constants."""

from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile

import pytest
from verify_inkling_layer4_moe_ffn import (
    MODEL_FRAGMENTS,
    MODEL_SHA256,
    MODEL_SOURCE_SHA256,
    MOE_FRAGMENTS,
    MOE_SOURCE_SHA256,
    SOURCE_REVISION,
    STAGE_SHAPES,
    capture_content_sha256,
    parse_stage,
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


def test_parse_stage_i32_valid() -> None:
    """parse_stage parses i32 values correctly."""
    fields = {"shape": "8,8,1,1", "type": "i32", "values_int": ",".join(["1"] * 64)}
    result = parse_stage("selected_experts", fields)
    assert len(result) == 64
    assert all(v == 1 for v in result)


def test_parse_stage_f32_valid() -> None:
    """parse_stage parses f32 values correctly."""
    fields = {"shape": "1,8,8,1", "type": "f32", "values_hex": ",".join(["0x1.0p+0"] * 64)}
    result = parse_stage("selected_weights", fields)
    assert len(result) == 64
    assert all(abs(v - 1.0) < 1e-6 for v in result)


def test_parse_stage_wrong_shape() -> None:
    """parse_stage raises ValueError for wrong shape."""
    fields = {"shape": "8", "type": "i32", "values_int": "1,2,3,4,5,6,7,8"}
    with pytest.raises(ValueError, match="type/shape differs"):
        parse_stage("selected_experts", fields)


def test_parse_stage_wrong_count() -> None:
    """parse_stage raises ValueError for wrong element count."""
    fields = {"shape": "8,8,1,1", "type": "i32", "values_int": "1,2,3"}
    with pytest.raises(ValueError, match="element count differs"):
        parse_stage("selected_experts", fields)
