#!/usr/bin/env python3
"""Tests for verify_inkling_attn_output_projection constants."""

from __future__ import annotations

from verify_inkling_attn_output_projection import MODEL_SHA256, SLOTS, SOURCE_REVISION, STAGES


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


def test_stages_structure() -> None:
    """STAGES is a set."""
    assert isinstance(STAGES, set)
    assert len(STAGES) > 0
