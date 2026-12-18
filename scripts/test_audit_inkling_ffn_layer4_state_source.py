#!/usr/bin/env python3
"""Tests for audit_inkling_ffn_layer4_state_source constants and audit function."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from audit_inkling_ffn_layer4_state_source import (
    INVENTORY_SHA256,
    LAYER5_CAPTURE_SHA256,
    MODEL_SHA256,
    SOURCE_REVISION,
    audit,
)


def test_source_revision_format() -> None:
    """SOURCE_REVISION is a valid git revision string."""
    assert len(SOURCE_REVISION) == 40
    assert all(c in "0123456789abcdef" for c in SOURCE_REVISION)


def test_audit_rejects_missing_upstream(tmp_path: Path) -> None:
    """audit raises subprocess error when upstream does not exist."""
    upstream = tmp_path / "nonexistent"
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    with pytest.raises(subprocess.CalledProcessError):
        audit(upstream, evidence)


def test_model_sha256_format() -> None:
    """MODEL_SHA256 is a valid hex string."""
    assert len(MODEL_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in MODEL_SHA256)


def test_layer5_capture_sha256_format() -> None:
    """LAYER5_CAPTURE_SHA256 is a valid hex string."""
    assert len(LAYER5_CAPTURE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in LAYER5_CAPTURE_SHA256)


def test_inventory_sha256_format() -> None:
    """INVENTORY_SHA256 is a valid hex string."""
    assert len(INVENTORY_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in INVENTORY_SHA256)
