#!/usr/bin/env python3
"""Tests for extract_inkling_layer0_relative_payloads constants."""

from __future__ import annotations

from extract_inkling_layer0_relative_payloads import MODEL_SHA256, TENSORS


def test_model_sha256_format() -> None:
    """MODEL_SHA256 is a valid hex string."""
    assert len(MODEL_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in MODEL_SHA256)


def test_tensors_structure() -> None:
    """TENSORS is a dict with expected structure."""
    assert isinstance(TENSORS, dict)
    assert len(TENSORS) > 0
    for name, (filename, type_id, shape, byte_size) in TENSORS.items():
        assert isinstance(name, str)
        assert isinstance(filename, str)
        assert isinstance(type_id, int)
        assert isinstance(shape, tuple)
        assert isinstance(byte_size, int)
