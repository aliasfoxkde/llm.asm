#!/usr/bin/env python3
"""Tests for audit_inkling_layer0_operator_sources constants."""

from __future__ import annotations

from audit_inkling_layer0_operator_sources import (
    INVENTORY_SHA256,
    LAYER0_CAPTURE_SHA256,
    LAYER0_TENSORS,
    MODEL_SHA256,
    SOURCE_REVISION,
)


def test_source_revision_format() -> None:
    """SOURCE_REVISION is a valid git revision string."""
    assert len(SOURCE_REVISION) == 40
    assert all(c in "0123456789abcdef" for c in SOURCE_REVISION)


def test_model_sha256_format() -> None:
    """MODEL_SHA256 is a valid hex string."""
    assert len(MODEL_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in MODEL_SHA256)


def test_layer0_capture_sha256_format() -> None:
    """LAYER0_CAPTURE_SHA256 is a valid hex string."""
    assert len(LAYER0_CAPTURE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in LAYER0_CAPTURE_SHA256)


def test_inventory_sha256_format() -> None:
    """INVENTORY_SHA256 is a valid hex string."""
    assert len(INVENTORY_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in INVENTORY_SHA256)


def test_layer0_tensors_structure() -> None:
    """LAYER0_TENSORS is a dict with expected structure."""
    assert isinstance(LAYER0_TENSORS, dict)
    assert len(LAYER0_TENSORS) > 0
    for name, (shape, type_name) in LAYER0_TENSORS.items():
        assert isinstance(name, str)
        assert isinstance(shape, list)
        assert isinstance(type_name, str)
        assert len(shape) > 0
        for dim in shape:
            assert isinstance(dim, int)
