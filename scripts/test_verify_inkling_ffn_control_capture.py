#!/usr/bin/env python3
"""Tests for verify_inkling_ffn_control_capture constants."""

from __future__ import annotations

from verify_inkling_ffn_control_capture import (
    ELEMENTS,
    MODEL_SHA256,
    ROLES,
    SHAPE,
    SLOTS,
    SOURCE_REVISION,
    TOLERANCE,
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
    """SLOTS is a tuple of strings."""
    assert isinstance(SLOTS, tuple)
    assert len(SLOTS) == 2
    for slot in SLOTS:
        assert isinstance(slot, str)


def test_roles_structure() -> None:
    """ROLES is a tuple."""
    assert isinstance(ROLES, tuple)
    assert len(ROLES) > 0


def test_shape_structure() -> None:
    """SHAPE is a tuple of integers."""
    assert isinstance(SHAPE, tuple)
    assert len(SHAPE) == 4
    for dim in SHAPE:
        assert isinstance(dim, int)


def test_elements_value() -> None:
    """ELEMENTS is the expected integer."""
    assert isinstance(ELEMENTS, int)
    assert ELEMENTS == 2304 * 8 * 1 * 1


def test_tolerance_value() -> None:
    """TOLERANCE is the expected float."""
    assert isinstance(TOLERANCE, float)
    assert TOLERANCE == 2e-5
