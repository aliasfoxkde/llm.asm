#!/usr/bin/env python3
"""Tests for fuzz_asmbin constants."""

from __future__ import annotations

from fuzz_asmbin import FIELDS


def test_fields_structure() -> None:
    """FIELDS is a list of tuples."""
    assert isinstance(FIELDS, list)
    assert len(FIELDS) > 0
    for field in FIELDS:
        assert isinstance(field, tuple)
        assert len(field) == 3
        name, offset, fmt = field
        assert isinstance(name, str)
        assert isinstance(offset, int)
        assert isinstance(fmt, str)
