#!/usr/bin/env python3
"""Tests for check_inkling_model_metadata helpers."""

from __future__ import annotations

import pytest
from check_inkling_model_metadata import _routing_scale


def test_routing_scale_valid() -> None:
    """_routing_scale parses valid routing strings."""
    result = _routing_scale("sigmoid top-8 routing scale 2.5")
    assert isinstance(result, float)
    assert result == 2.5


def test_routing_scale_invalid() -> None:
    """_routing_scale raises ValueError for invalid strings."""
    with pytest.raises(ValueError):
        _routing_scale("invalid routing")
