#!/usr/bin/env python3
"""Tests for audit_isa constants and helpers."""

from __future__ import annotations

from audit_isa import INSTRUCTION_LINE, LEGACY_V_MNEMONICS


def test_instruction_line_pattern() -> None:
    """INSTRUCTION_LINE is a compiled regex pattern."""
    assert hasattr(INSTRUCTION_LINE, "match")
    assert hasattr(INSTRUCTION_LINE, "search")


def test_legacy_v_mnemonics_structure() -> None:
    """LEGACY_V_MNEMONICS is a set of strings."""
    assert isinstance(LEGACY_V_MNEMONICS, set)
    assert len(LEGACY_V_MNEMONICS) > 0
    for mnemonic in LEGACY_V_MNEMONICS:
        assert isinstance(mnemonic, str)
        assert len(mnemonic) > 0
