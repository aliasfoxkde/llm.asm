#!/usr/bin/env python3
"""Tests for verify_inkling_layer4_attention_bridge constants."""

from __future__ import annotations

from verify_inkling_layer4_attention_bridge import (
    GGML_SIMD_SOURCE_SHA256,
    GGML_VEC_SOURCE_SHA256,
    GRAPH_SOURCE_SHA256,
    MODEL_SHA256,
    MODEL_SOURCE_SHA256,
    SOURCE_FRAGMENTS,
    SOURCE_REVISION,
    STAGE_SHAPES,
    TRAILING_METADATA_KEYS,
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


def test_graph_source_sha256_format() -> None:
    """GRAPH_SOURCE_SHA256 is a valid hex string."""
    assert isinstance(GRAPH_SOURCE_SHA256, str)
    assert len(GRAPH_SOURCE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in GRAPH_SOURCE_SHA256)


def test_ggml_vec_source_sha256_format() -> None:
    """GGML_VEC_SOURCE_SHA256 is a valid hex string."""
    assert isinstance(GGML_VEC_SOURCE_SHA256, str)
    assert len(GGML_VEC_SOURCE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in GGML_VEC_SOURCE_SHA256)


def test_ggml_simd_source_sha256_format() -> None:
    """GGML_SIMD_SOURCE_SHA256 is a valid hex string."""
    assert isinstance(GGML_SIMD_SOURCE_SHA256, str)
    assert len(GGML_SIMD_SOURCE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in GGML_SIMD_SOURCE_SHA256)


def test_trailing_metadata_keys_structure() -> None:
    """TRAILING_METADATA_KEYS is a set of strings."""
    assert isinstance(TRAILING_METADATA_KEYS, set)
    assert len(TRAILING_METADATA_KEYS) > 0
    for item in TRAILING_METADATA_KEYS:
        assert isinstance(item, str)


def test_stage_shapes_structure() -> None:
    """STAGE_SHAPES is a dict."""
    assert isinstance(STAGE_SHAPES, dict)
    assert len(STAGE_SHAPES) > 0


def test_source_fragments_structure() -> None:
    """SOURCE_FRAGMENTS is a tuple."""
    assert isinstance(SOURCE_FRAGMENTS, tuple)
    assert len(SOURCE_FRAGMENTS) > 0
