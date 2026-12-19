#!/usr/bin/env python3
"""Tests for verify_inkling_layer1_ffn_input_join constants."""

from __future__ import annotations

from verify_inkling_layer1_ffn_input_join import (
    GRAPH_SOURCE_SHA256,
    POST_CONV_CAPTURE_SHA256,
    STAGE_SHAPES,
)


def test_graph_source_sha256_format() -> None:
    """GRAPH_SOURCE_SHA256 is a valid hex string."""
    assert isinstance(GRAPH_SOURCE_SHA256, str)
    assert len(GRAPH_SOURCE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in GRAPH_SOURCE_SHA256)


def test_post_conv_capture_sha256_format() -> None:
    """POST_CONV_CAPTURE_SHA256 is a valid hex string."""
    assert isinstance(POST_CONV_CAPTURE_SHA256, str)
    assert len(POST_CONV_CAPTURE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in POST_CONV_CAPTURE_SHA256)


def test_stage_shapes_structure() -> None:
    """STAGE_SHAPES is a dict with expected keys."""
    assert isinstance(STAGE_SHAPES, dict)
    assert len(STAGE_SHAPES) > 0
    for key, value in STAGE_SHAPES.items():
        assert isinstance(key, str)
        assert isinstance(value, tuple)
        assert len(value) == 2
        shape, node = value
        assert isinstance(shape, tuple)
        assert isinstance(node, str)
