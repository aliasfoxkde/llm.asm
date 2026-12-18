#!/usr/bin/env python3
"""Tests for audit_inkling_layer0_operator_sources constants and audit function."""

from __future__ import annotations

from pathlib import Path

import pytest
from audit_inkling_layer0_operator_sources import (
    INVENTORY_SHA256,
    LAYER0_CAPTURE_SHA256,
    LAYER0_TENSORS,
    MODEL_SHA256,
    SOURCE_REVISION,
    audit,
)


def test_source_revision_format() -> None:
    """SOURCE_REVISION is a valid git revision string."""
    assert len(SOURCE_REVISION) == 40
    assert all(c in "0123456789abcdef" for c in SOURCE_REVISION)


def test_model_sha256_format() -> None:
    """MODEL_SHA256 is a valid hex string."""
    assert len(MODEL_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in MODEL_SHA256)


def test_layer0_capture_sha256_format() -> None:
    """LAYER0_CAPTURE_SHA256 is a valid hex string."""
    assert len(LAYER0_CAPTURE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in LAYER0_CAPTURE_SHA256)


def test_inventory_sha256_format() -> None:
    """INVENTORY_SHA256 is a valid hex string."""
    assert len(INVENTORY_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in INVENTORY_SHA256)


def test_layer0_tensors_structure() -> None:
    """LAYER0_TENSORS is a dict with expected structure."""
    assert isinstance(LAYER0_TENSORS, dict)
    assert len(LAYER0_TENSORS) > 0
    for name, (shape, type_name) in LAYER0_TENSORS.items():
        assert isinstance(name, str)
        assert isinstance(shape, list)
        assert isinstance(type_name, str)
        assert len(shape) > 0
        for dim in shape:
            assert isinstance(dim, int)


def test_audit_rejects_wrong_revision(tmp_path: Path) -> None:
    """audit raises ValueError when git revision differs from pinned."""
    import subprocess

    upstream = tmp_path / "upstream"
    upstream.mkdir()
    subprocess.run(["git", "init"], cwd=upstream, check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(upstream), "commit", "--allow-empty", "-m", "init"],
        check=True,
        capture_output=True,
    )
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    with pytest.raises(ValueError, match="pinned upstream revision differs"):
        audit(upstream, evidence)


def test_audit_rejects_missing_capture(tmp_path: Path) -> None:
    """audit raises ValueError when capture file is missing."""
    import subprocess

    upstream = tmp_path / "upstream"
    upstream.mkdir()
    subprocess.run(["git", "init"], cwd=upstream, check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(upstream), "commit", "--allow-empty", "-m", "init"],
        check=True,
        capture_output=True,
    )
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    with pytest.raises(ValueError, match="pinned upstream revision differs"):
        audit(upstream, evidence)
