#!/usr/bin/env python3
"""Tests for audit_inkling_layer0_attention_join constants."""

from __future__ import annotations

from audit_inkling_layer0_attention_join import CAPTURES, JOIN_TENSORS, MODEL_SHA256, REVISION


def test_revision_format() -> None:
    """REVISION is a valid git revision string."""
    assert len(REVISION) == 40
    assert all(c in "0123456789abcdef" for c in REVISION)


def test_model_sha256_format() -> None:
    """MODEL_SHA256 is a valid hex string."""
    assert len(MODEL_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in MODEL_SHA256)


def test_captures_structure() -> None:
    """CAPTURES is a dict with expected structure."""
    assert isinstance(CAPTURES, dict)
    assert "q" in CAPTURES
    assert "k" in CAPTURES
    assert "v" in CAPTURES
    assert "relative" in CAPTURES
    for key, value in CAPTURES.items():
        assert isinstance(key, str)
        assert isinstance(value, tuple)
        assert len(value) == 2
        for item in value:
            assert isinstance(item, str)


def test_join_tensors_structure() -> None:
    """JOIN_TENSORS is a tuple of strings."""
    assert isinstance(JOIN_TENSORS, tuple)
    assert len(JOIN_TENSORS) > 0
    for tensor in JOIN_TENSORS:
        assert isinstance(tensor, str)
        assert len(tensor) > 0
