#!/usr/bin/env python3
"""Tests for verify_inkling_layer1_output_projection constants."""

from __future__ import annotations

from verify_inkling_layer1_output_projection import (
    EXPECTED_NODES,
    EXPECTED_SHAPES,
    GATE_CAPTURE_SHA256,
    SOURCE_FILE_SHA256,
    WEIGHT_PAYLOAD_SHA256,
)


def test_source_file_sha256_format() -> None:
    """SOURCE_FILE_SHA256 is a valid hex string."""
    assert isinstance(SOURCE_FILE_SHA256, str)
    assert len(SOURCE_FILE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in SOURCE_FILE_SHA256)


def test_gate_capture_sha256_format() -> None:
    """GATE_CAPTURE_SHA256 is a valid hex string."""
    assert isinstance(GATE_CAPTURE_SHA256, str)
    assert len(GATE_CAPTURE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in GATE_CAPTURE_SHA256)


def test_weight_payload_sha256_format() -> None:
    """WEIGHT_PAYLOAD_SHA256 is a valid hex string."""
    assert isinstance(WEIGHT_PAYLOAD_SHA256, str)
    assert len(WEIGHT_PAYLOAD_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in WEIGHT_PAYLOAD_SHA256)


def test_expected_shapes_structure() -> None:
    """EXPECTED_SHAPES is a dict."""
    assert isinstance(EXPECTED_SHAPES, dict)
    assert len(EXPECTED_SHAPES) > 0


def test_expected_nodes_structure() -> None:
    """EXPECTED_NODES is a dict."""
    assert isinstance(EXPECTED_NODES, dict)
    assert len(EXPECTED_NODES) > 0
