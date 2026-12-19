#!/usr/bin/env python3
"""Tests for audit_inkling_ffn_block_state_sources constants and audit function."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from audit_inkling_ffn_block_state_sources import (
    ANCHORS,
    INVENTORY_SHA256,
    MODEL_SHA256,
    RAW_TRACE_SHA256,
    SOURCE_REVISION,
    TOKEN_FIXTURE_SHA256,
    audit,
)


def test_audit_rejects_missing_upstream(tmp_path: Path) -> None:
    """audit raises subprocess error when upstream does not exist."""
    upstream = tmp_path / "nonexistent"
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    with pytest.raises(subprocess.CalledProcessError):
        audit(upstream, evidence)


def test_source_revision_format() -> None:
    """SOURCE_REVISION is a valid git revision string."""
    assert len(SOURCE_REVISION) == 40
    assert all(c in "0123456789abcdef" for c in SOURCE_REVISION)


def test_model_sha256_format() -> None:
    """MODEL_SHA256 is a valid hex string."""
    assert len(MODEL_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in MODEL_SHA256)


def test_raw_trace_sha256_format() -> None:
    """RAW_TRACE_SHA256 is a valid hex string."""
    assert len(RAW_TRACE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in RAW_TRACE_SHA256)


def test_token_fixture_sha256_format() -> None:
    """TOKEN_FIXTURE_SHA256 is a valid hex string."""
    assert len(TOKEN_FIXTURE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in TOKEN_FIXTURE_SHA256)


def test_inventory_sha256_format() -> None:
    """INVENTORY_SHA256 is a valid hex string."""
    assert len(INVENTORY_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in INVENTORY_SHA256)


def test_anchors_structure() -> None:
    """ANCHORS is a tuple of strings."""
    assert isinstance(ANCHORS, tuple)
    assert len(ANCHORS) > 0
    for anchor in ANCHORS:
        assert isinstance(anchor, str)
        assert len(anchor) > 0
