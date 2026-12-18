#!/usr/bin/env python3
"""Tests for verify_inkling_ffn_mix_audit constants."""

from __future__ import annotations

from verify_inkling_ffn_mix_audit import BLOCKS, INDEXES, MODEL_SHA256, SOURCE_REVISION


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


def test_indexes_structure() -> None:
    """INDEXES is a tuple of integers."""
    assert isinstance(INDEXES, tuple)
    assert len(INDEXES) == 3
    for idx in INDEXES:
        assert isinstance(idx, int)


def test_blocks_structure() -> None:
    """BLOCKS is a tuple of integers."""
    assert isinstance(BLOCKS, tuple)
    assert len(BLOCKS) == 3
    for block in BLOCKS:
        assert isinstance(block, int)
