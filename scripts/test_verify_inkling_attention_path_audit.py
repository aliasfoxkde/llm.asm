#!/usr/bin/env python3
"""Tests for verify_inkling_attention_path_audit constants."""

from __future__ import annotations

from verify_inkling_attention_path_audit import (
    FLASH_NODES,
    MODEL_SHA256,
    SINK_NODES,
    SLOTS,
    SOURCE_REVISION,
    SUB_NODES,
    TABLE_NODES,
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


def test_slots_structure() -> None:
    """SLOTS is a tuple of integers."""
    assert isinstance(SLOTS, tuple)
    assert len(SLOTS) == 3
    for slot in SLOTS:
        assert isinstance(slot, int)


def test_node_constants() -> None:
    """Node constants are tuples of strings."""
    for nodes in (TABLE_NODES, SUB_NODES, FLASH_NODES, SINK_NODES):
        assert isinstance(nodes, tuple)
        assert len(nodes) == 3
        for node in nodes:
            assert isinstance(node, str)
            assert len(node) > 0
