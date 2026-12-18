#!/usr/bin/env python3
"""Tests for audit_inkling_loop_message_sources constants and audit function."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from audit_inkling_loop_message_sources import MESSAGE_SHA256, SLOTS, audit


def test_message_sha256_format() -> None:
    """MESSAGE_SHA256 is a valid hex string."""
    assert len(MESSAGE_SHA256) == 64
    assert all(c in "0123456789abcdef" for c in MESSAGE_SHA256)


def test_slots_structure() -> None:
    """SLOTS is a tuple of strings."""
    assert isinstance(SLOTS, tuple)
    assert len(SLOTS) == 2
    for slot in SLOTS:
        assert isinstance(slot, str)


def test_audit_rejects_missing_source_root(tmp_path: Path) -> None:
    """audit raises subprocess error when source root does not exist."""
    root = tmp_path / "nonexistent"
    sidecar = tmp_path / "sidecar.json"
    sidecar.write_text("{}")
    with pytest.raises(subprocess.CalledProcessError):
        audit(root, sidecar)
