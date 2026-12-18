#!/usr/bin/env python3
"""Tests for verify_inkling_ffn_mix_graph_audit constants."""

from __future__ import annotations

from verify_inkling_ffn_mix_graph_audit import (
    GRAPH_INDEXES,
    MODEL_SHA256,
    QUERY_TENSORS,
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


def test_graph_indexes_structure() -> None:
    """GRAPH_INDEXES is a tuple of integers."""
    assert isinstance(GRAPH_INDEXES, tuple)
    assert len(GRAPH_INDEXES) == 3
    for idx in GRAPH_INDEXES:
        assert isinstance(idx, int)


def test_query_tensors_structure() -> None:
    """QUERY_TENSORS is a tuple of strings."""
    assert isinstance(QUERY_TENSORS, tuple)
    assert len(QUERY_TENSORS) == 3
    for tensor in QUERY_TENSORS:
        assert isinstance(tensor, str)
