#!/usr/bin/env python3
"""Tests for verify_inkling_layer0_v_projection_capture constants."""

from __future__ import annotations

from verify_inkling_layer0_v_projection_capture import EXPECTED_ROLES, ROOT


def test_root_path() -> None:
    """ROOT is a Path object."""
    assert isinstance(ROOT, type(ROOT.parent))


def test_expected_roles_structure() -> None:
    """EXPECTED_ROLES is a dict with expected keys."""
    assert isinstance(EXPECTED_ROLES, dict)
    assert len(EXPECTED_ROLES) > 0
    for key, value in EXPECTED_ROLES.items():
        assert isinstance(key, str)
        assert isinstance(value, tuple)
        assert len(value) == 2
        dtype, shape = value
        assert isinstance(dtype, str)
        assert isinstance(shape, tuple)
