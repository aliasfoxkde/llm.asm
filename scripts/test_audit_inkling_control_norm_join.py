#!/usr/bin/env python3
"""Tests for audit_inkling_control_norm_join constants and audit function."""

from __future__ import annotations

from pathlib import Path

import pytest
from audit_inkling_control_norm_join import ELEMENTS, SLOTS, audit


def test_slots_structure() -> None:
    """SLOTS is a tuple of strings."""
    assert isinstance(SLOTS, tuple)
    assert len(SLOTS) == 2
    for slot in SLOTS:
        assert isinstance(slot, str)


def test_elements_value() -> None:
    """ELEMENTS is the expected integer."""
    assert isinstance(ELEMENTS, int)
    assert ELEMENTS == 2304 * 8


def test_audit_rejects_missing_model(tmp_path: Path) -> None:
    """audit raises FileNotFoundError when model file does not exist."""
    model = tmp_path / "nonexistent.bin"
    mix_trace = tmp_path / "mix.json"
    norm_trace = tmp_path / "norm.json"
    mix_trace.write_text("{}")
    norm_trace.write_text("{}")
    with pytest.raises(FileNotFoundError):
        audit(model, mix_trace, norm_trace)
