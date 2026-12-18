#!/usr/bin/env python3
"""Tests for compare_inkling_layer4_moe_benchmarks constants."""

from __future__ import annotations

from compare_inkling_layer4_moe_benchmarks import EXACT_FIELDS


def test_exact_fields_structure() -> None:
    """EXACT_FIELDS is a tuple of tuples."""
    assert isinstance(EXACT_FIELDS, tuple)
    assert len(EXACT_FIELDS) > 0
    for field in EXACT_FIELDS:
        assert isinstance(field, tuple)
        assert len(field) == 2
        group, name = field
        assert isinstance(group, str)
        assert isinstance(name, str)
