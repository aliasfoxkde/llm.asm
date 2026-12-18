#!/usr/bin/env python3
"""Tests for inkling_topk_runtime structure and functionality."""

from __future__ import annotations

from pathlib import Path

import inkling_topk_runtime
import numpy as np
import pytest
from inkling_topk_runtime import InklingTopK


def test_module_imports() -> None:
    """inkling_topk_runtime module can be imported."""
    assert hasattr(inkling_topk_runtime, "InklingTopK")


def test_inkling_topk_class_structure() -> None:
    """InklingTopK class has expected methods."""
    assert hasattr(inkling_topk_runtime.InklingTopK, "select")
    assert hasattr(inkling_topk_runtime.InklingTopK, "close")
    assert hasattr(inkling_topk_runtime.InklingTopK, "__enter__")
    assert hasattr(inkling_topk_runtime.InklingTopK, "__exit__")


def test_topk_selects_correct_indices() -> None:
    """InklingTopK.select returns correct top-k indices."""
    root = Path(__file__).resolve().parents[1]
    with InklingTopK(root) as topk:
        scores = np.array([[1.0, 5.0, 3.0, 2.0], [4.0, 6.0, 8.0, 7.0]], dtype=np.float32)
        indices = topk.select(scores, k=2)
        assert indices.shape == (2, 2)
        assert indices.dtype == np.int32
        assert set(indices[0].tolist()) == {1, 2}
        assert set(indices[1].tolist()) == {2, 3}


def test_topk_rejects_invalid_k() -> None:
    """InklingTopK.select raises ValueError for invalid k."""
    root = Path(__file__).resolve().parents[1]
    with InklingTopK(root) as topk:
        scores = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
        with pytest.raises(ValueError, match="top-k input shape or k is invalid"):
            topk.select(scores, k=0)
        with pytest.raises(ValueError, match="top-k input shape or k is invalid"):
            topk.select(scores, k=5)
