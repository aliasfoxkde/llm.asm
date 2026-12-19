#!/usr/bin/env python3
"""Tests for verify_inkling_layer3_post_conv constants."""

from __future__ import annotations

from verify_inkling_layer3_post_conv import (
    CPU_OPS_SOURCE_SHA256,
    GRAPH_SOURCE_SHA256,
    STAGES,
)


def test_graph_source_sha256_format() -> None:
    """GRAPH_SOURCE_SHA256 is a valid hex string."""
    assert isinstance(GRAPH_SOURCE_SHA256, str)
    assert len(GRAPH_SOURCE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in GRAPH_SOURCE_SHA256)


def test_cpu_ops_source_sha256_format() -> None:
    """CPU_OPS_SOURCE_SHA256 is a valid hex string."""
    assert isinstance(CPU_OPS_SOURCE_SHA256, str)
    assert len(CPU_OPS_SOURCE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in CPU_OPS_SOURCE_SHA256)


def test_stages_structure() -> None:
    """STAGES is a dict with expected keys."""
    assert isinstance(STAGES, dict)
    assert len(STAGES) > 0
    for key, value in STAGES.items():
        assert isinstance(key, str)
        assert isinstance(value, tuple)
        assert len(value) == 2
        shape, node = value
        assert isinstance(shape, tuple)
        assert node is None or isinstance(node, str)
