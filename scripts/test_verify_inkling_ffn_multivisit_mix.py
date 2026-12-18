#!/usr/bin/env python3
"""Tests for verify_inkling_ffn_multivisit_mix constants."""

from __future__ import annotations

from verify_inkling_ffn_multivisit_mix import (
    MIX_ROLES,
    MODEL_SHA256,
    REVISION,
    SLOTS,
)


def test_model_sha256_format() -> None:
    """MODEL_SHA256 is a valid hex string."""
    assert isinstance(MODEL_SHA256, str)
    assert len(MODEL_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in MODEL_SHA256)


def test_revision_format() -> None:
    """REVISION is a valid hex string."""
    assert isinstance(REVISION, str)
    assert len(REVISION) == 40
    assert all(c in "0123456789abcdef" for c in REVISION)


def test_slots_structure() -> None:
    """SLOTS is a tuple of strings."""
    assert isinstance(SLOTS, tuple)
    assert len(SLOTS) == 2
    for slot in SLOTS:
        assert isinstance(slot, str)


def test_mix_roles_structure() -> None:
    """MIX_ROLES is a set of strings."""
    assert isinstance(MIX_ROLES, set)
    assert len(MIX_ROLES) > 0
    for role in MIX_ROLES:
        assert isinstance(role, str)
