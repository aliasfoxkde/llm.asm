#!/usr/bin/env python3
"""Tests for verify_inkling_layer4_attn_gate constants."""

from __future__ import annotations

from verify_inkling_layer4_attn_gate import (
    SOURCE_FILE_SHA256,
    STAGE_METADATA_NODES,
    STAGE_SHAPES,
)


def test_source_file_sha256_format() -> None:
    """SOURCE_FILE_SHA256 is a valid hex string."""
    assert isinstance(SOURCE_FILE_SHA256, str)
    assert len(SOURCE_FILE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in SOURCE_FILE_SHA256)


def test_stage_shapes_structure() -> None:
    """STAGE_SHAPES is a dict with expected keys."""
    assert isinstance(STAGE_SHAPES, dict)
    assert len(STAGE_SHAPES) > 0
    for key, value in STAGE_SHAPES.items():
        assert isinstance(key, str)
        assert isinstance(value, tuple)


def test_stage_metadata_nodes_structure() -> None:
    """STAGE_METADATA_NODES is a dict."""
    assert isinstance(STAGE_METADATA_NODES, dict)
    assert len(STAGE_METADATA_NODES) > 0
