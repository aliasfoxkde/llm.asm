#!/usr/bin/env python3
"""Tests for inkling_operator_dispatch: each operator reachable, unsupported fails closed."""

from __future__ import annotations

from pathlib import Path

import pytest
from inkling_operator_dispatch import _OPERATOR_SOURCES, InklingOperatorDispatch

ROOT = Path(__file__).resolve().parents[1]


def test_module_imports() -> None:
    """inkling_operator_dispatch module can be imported."""
    assert hasattr(InklingOperatorDispatch, "bind")
    assert hasattr(InklingOperatorDispatch, "list_operators")
    assert hasattr(InklingOperatorDispatch, "close")
    assert hasattr(InklingOperatorDispatch, "__enter__")
    assert hasattr(InklingOperatorDispatch, "__exit__")


def test_list_operators_matches_registry() -> None:
    """list_operators returns all registered operator types."""
    with InklingOperatorDispatch(ROOT) as dispatch:
        assert dispatch.list_operators() == sorted(_OPERATOR_SOURCES.keys())


def test_each_operator_is_reachable() -> None:
    """Each registered operator type can be compiled and bound."""
    with InklingOperatorDispatch(ROOT) as dispatch:
        for operator_type in _OPERATOR_SOURCES:
            binding = dispatch.bind(operator_type)
            assert binding.operator_type == operator_type
            assert binding.source_file == _OPERATOR_SOURCES[operator_type][0]
            assert binding.function is not None


def test_unsupported_operator_fails_closed() -> None:
    """Unsupported operator types raise ValueError before any partial write."""
    with InklingOperatorDispatch(ROOT) as dispatch:
        with pytest.raises(ValueError, match="unsupported operator type"):
            dispatch.bind("flash_attention")
        with pytest.raises(ValueError, match="unsupported operator type"):
            dispatch.bind("gate")
        with pytest.raises(ValueError, match="unsupported operator type"):
            dispatch.bind("join")
        with pytest.raises(ValueError, match="unsupported operator type"):
            dispatch.bind("relative_logits")


def test_closed_dispatch_fails_closed() -> None:
    """Binding after close raises ValueError."""
    dispatch = InklingOperatorDispatch(ROOT)
    dispatch.close()
    with pytest.raises(ValueError, match="dispatch is closed"):
        dispatch.bind("matmul")


def test_binding_is_cached() -> None:
    """Repeated bind returns the same binding without recompiling."""
    with InklingOperatorDispatch(ROOT) as dispatch:
        first = dispatch.bind("matmul")
        second = dispatch.bind("matmul")
        assert first is second
