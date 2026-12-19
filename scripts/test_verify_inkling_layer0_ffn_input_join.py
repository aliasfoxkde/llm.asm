#!/usr/bin/env python3
"""Tests for verify_inkling_layer0_ffn_input_join constants and digest function."""

from __future__ import annotations

import hashlib
from pathlib import Path

from verify_inkling_layer0_ffn_input_join import (
    CONTEXT_SOURCE_SHA256,
    MODEL_SHA256,
    MODEL_SOURCE_SHA256,
    SOURCE_REVISION,
    digest,
)


def test_digest_matches_hashlib(tmp_path: Path) -> None:
    """digest computes SHA256 matching hashlib."""
    content = b"test content"
    path = tmp_path / "test.bin"
    path.write_bytes(content)
    result = digest(path)
    assert result == hashlib.sha256(content).hexdigest()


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


def test_model_source_sha256_format() -> None:
    """MODEL_SOURCE_SHA256 is a valid hex string."""
    assert isinstance(MODEL_SOURCE_SHA256, str)
    assert len(MODEL_SOURCE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in MODEL_SOURCE_SHA256)


def test_context_source_sha256_format() -> None:
    """CONTEXT_SOURCE_SHA256 is a valid hex string."""
    assert isinstance(CONTEXT_SOURCE_SHA256, str)
    assert len(CONTEXT_SOURCE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in CONTEXT_SOURCE_SHA256)
