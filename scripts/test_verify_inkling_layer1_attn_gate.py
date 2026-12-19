#!/usr/bin/env python3
"""Tests for verify_inkling_layer1_attn_gate constants."""

from __future__ import annotations

from verify_inkling_layer1_attn_gate import (
    EXPECTED_METADATA_NODES,
    EXPECTED_NODES,
    FLASH_CAPTURE_SHA256,
    SOURCE_FILE_SHA256,
    STAGE_SHAPES,
)


def test_source_file_sha256_format() -> None:
    """SOURCE_FILE_SHA256 is a valid hex string."""
    assert isinstance(SOURCE_FILE_SHA256, str)
    assert len(SOURCE_FILE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in SOURCE_FILE_SHA256)


def test_flash_capture_sha256_format() -> None:
    """FLASH_CAPTURE_SHA256 is a valid hex string."""
    assert isinstance(FLASH_CAPTURE_SHA256, str)
    assert len(FLASH_CAPTURE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in FLASH_CAPTURE_SHA256)


def test_stage_shapes_structure() -> None:
    """STAGE_SHAPES is a dict."""
    assert isinstance(STAGE_SHAPES, dict)
    assert len(STAGE_SHAPES) > 0


def test_expected_nodes_structure() -> None:
    """EXPECTED_NODES is a dict."""
    assert isinstance(EXPECTED_NODES, dict)
    assert len(EXPECTED_NODES) > 0


def test_expected_metadata_nodes_structure() -> None:
    """EXPECTED_METADATA_NODES is a dict."""
    assert isinstance(EXPECTED_METADATA_NODES, dict)
    assert len(EXPECTED_METADATA_NODES) > 0
