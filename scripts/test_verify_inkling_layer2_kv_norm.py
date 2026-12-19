#!/usr/bin/env python3
"""Tests for verify_inkling_layer2_kv_norm constants."""

from __future__ import annotations

from verify_inkling_layer2_kv_norm import (
    CPU_FRAGMENTS,
    CPU_OPS_SHA256,
    MODEL_FRAGMENTS,
)


def test_cpu_ops_sha256_format() -> None:
    """CPU_OPS_SHA256 is a valid hex string."""
    assert isinstance(CPU_OPS_SHA256, str)
    assert len(CPU_OPS_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in CPU_OPS_SHA256)


def test_model_fragments_structure() -> None:
    """MODEL_FRAGMENTS is a tuple of strings."""
    assert isinstance(MODEL_FRAGMENTS, tuple)
    assert len(MODEL_FRAGMENTS) > 0
    for fragment in MODEL_FRAGMENTS:
        assert isinstance(fragment, str)


def test_cpu_fragments_structure() -> None:
    """CPU_FRAGMENTS is a tuple of strings."""
    assert isinstance(CPU_FRAGMENTS, tuple)
    assert len(CPU_FRAGMENTS) > 0
    for fragment in CPU_FRAGMENTS:
        assert isinstance(fragment, str)
