#!/usr/bin/env python3
"""Tests for verify_inkling_flash_attn constants."""

from __future__ import annotations

from verify_inkling_flash_attn import (
    FLASH_NODES,
    MODEL_SHA256,
    SLOTS,
    SOURCE_REVISION,
    TENSOR_NAMES,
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


def test_flash_nodes_structure() -> None:
    """FLASH_NODES is a tuple of strings."""
    assert isinstance(FLASH_NODES, tuple)
    assert len(FLASH_NODES) == 3
    for node in FLASH_NODES:
        assert isinstance(node, str)


def test_tensor_names_structure() -> None:
    """TENSOR_NAMES is a tuple."""
    assert isinstance(TENSOR_NAMES, tuple)
    assert len(TENSOR_NAMES) > 0
