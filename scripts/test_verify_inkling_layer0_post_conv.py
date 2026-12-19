#!/usr/bin/env python3
"""Tests for verify_inkling_layer0_post_conv constants."""

from __future__ import annotations

from verify_inkling_layer0_post_conv import (
    METADATA_KEYS,
    MODEL_SHA256,
    SOURCE_REVISION,
    STAGES,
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


def test_stages_structure() -> None:
    """STAGES is a dict with expected keys."""
    assert isinstance(STAGES, dict)
    assert len(STAGES) > 0
    for key, value in STAGES.items():
        assert isinstance(key, str)
        assert isinstance(value, tuple)
        assert len(value) == 2
        shape, node = value
        assert isinstance(shape, tuple)
        assert isinstance(node, str)


def test_metadata_keys_structure() -> None:
    """METADATA_KEYS is a set."""
    assert isinstance(METADATA_KEYS, set)
    assert len(METADATA_KEYS) > 0
    for item in METADATA_KEYS:
        assert isinstance(item, str)
