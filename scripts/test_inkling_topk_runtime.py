#!/usr/bin/env python3
"""Tests for inkling_topk_runtime structure."""

from __future__ import annotations

import inkling_topk_runtime


def test_module_imports() -> None:
    """inkling_topk_runtime module can be imported."""
    assert hasattr(inkling_topk_runtime, "InklingTopK")


def test_inkling_topk_class_structure() -> None:
    """InklingTopK class has expected methods."""
    assert hasattr(inkling_topk_runtime.InklingTopK, "select")
    assert hasattr(inkling_topk_runtime.InklingTopK, "close")
    assert hasattr(inkling_topk_runtime.InklingTopK, "__enter__")
    assert hasattr(inkling_topk_runtime.InklingTopK, "__exit__")
