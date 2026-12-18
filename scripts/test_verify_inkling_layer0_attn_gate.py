#!/usr/bin/env python3
"""Tests for verify_inkling_layer0_attn_gate constants."""

from __future__ import annotations

from verify_inkling_layer0_attn_gate import (
    EXPECTED,
    EXPECTED_NODES,
    LATE_METADATA,
    MODEL_SHA256,
    P174_GATE_ACTIVATION_SHA256,
    P174_Q5_TRACE_SHA256,
    SOURCE_FILE_SHA256,
    SOURCE_REVISION,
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


def test_source_file_sha256_format() -> None:
    """SOURCE_FILE_SHA256 is a valid hex string."""
    assert isinstance(SOURCE_FILE_SHA256, str)
    assert len(SOURCE_FILE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in SOURCE_FILE_SHA256)


def test_p174_q5_trace_sha256_format() -> None:
    """P174_Q5_TRACE_SHA256 is a valid hex string."""
    assert isinstance(P174_Q5_TRACE_SHA256, str)
    assert len(P174_Q5_TRACE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in P174_Q5_TRACE_SHA256)


def test_p174_gate_activation_sha256_format() -> None:
    """P174_GATE_ACTIVATION_SHA256 is a valid hex string."""
    assert isinstance(P174_GATE_ACTIVATION_SHA256, str)
    assert len(P174_GATE_ACTIVATION_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in P174_GATE_ACTIVATION_SHA256)


def test_expected_structure() -> None:
    """EXPECTED is a dict."""
    assert isinstance(EXPECTED, dict)
    assert len(EXPECTED) > 0


def test_expected_nodes_structure() -> None:
    """EXPECTED_NODES is a dict."""
    assert isinstance(EXPECTED_NODES, dict)
    assert len(EXPECTED_NODES) > 0


def test_late_metadata_structure() -> None:
    """LATE_METADATA is a set of strings."""
    assert isinstance(LATE_METADATA, set)
    assert len(LATE_METADATA) > 0
    for item in LATE_METADATA:
        assert isinstance(item, str)
