#!/usr/bin/env python3
"""Tests for audit_inkling_router_weight_normalization constants and audit_sources function."""

from __future__ import annotations

from pathlib import Path

import pytest
from audit_inkling_router_weight_normalization import EXPECTED_FILES, SLOTS, audit_sources


def test_audit_sources_rejects_missing_root(tmp_path: Path) -> None:
    """audit_sources raises FileNotFoundError when root does not exist."""
    root = tmp_path / "nonexistent"
    with pytest.raises(FileNotFoundError, match="upstream source checkout is missing"):
        audit_sources(root)


def test_slots_structure() -> None:
    """SLOTS is a tuple of strings."""
    assert isinstance(SLOTS, tuple)
    assert len(SLOTS) == 3
    for slot in SLOTS:
        assert isinstance(slot, str)
        assert len(slot) > 0


def test_expected_files_structure() -> None:
    """EXPECTED_FILES is a dict with expected structure."""
    assert isinstance(EXPECTED_FILES, dict)
    assert len(EXPECTED_FILES) > 0
    for path, anchors in EXPECTED_FILES.items():
        assert isinstance(path, str)
        assert isinstance(anchors, tuple)
        assert len(anchors) > 0
        for anchor in anchors:
            assert isinstance(anchor, str)
            assert len(anchor) > 0
