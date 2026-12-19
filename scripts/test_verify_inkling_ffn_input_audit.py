#!/usr/bin/env python3
"""Tests for verify_inkling_ffn_input_audit constants and validate function."""

from __future__ import annotations

from pathlib import Path

import pytest
from verify_inkling_ffn_input_audit import INDEXES, MODEL_SHA256, SLOTS, SOURCE_REVISION, validate


def test_validate_rejects_missing_model(tmp_path: Path) -> None:
    """validate raises FileNotFoundError when model does not exist."""
    model = tmp_path / "nonexistent.gguf"
    trace = tmp_path / "trace.tsv"
    trace.write_text("format\tinkling-ffn-input-audit-v1\n")
    with pytest.raises(FileNotFoundError):
        validate(model, trace)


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


def test_slots_structure() -> None:
    """SLOTS is a tuple of integers."""
    assert isinstance(SLOTS, tuple)
    assert len(SLOTS) == 3
    for slot in SLOTS:
        assert isinstance(slot, int)
