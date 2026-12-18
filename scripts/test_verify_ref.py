#!/usr/bin/env python3
"""Tests for verify_ref alignment and metrics helpers."""

from __future__ import annotations

import numpy as np
from verify_ref import align64, metrics


def test_align64_already_aligned() -> None:
    """align64 returns same value when already 64-byte aligned."""
    assert align64(0) == 0
    assert align64(64) == 64
    assert align64(128) == 128
    assert align64(192) == 192


def test_align64_needs_alignment() -> None:
    """align64 rounds up to next 64-byte boundary."""
    assert align64(1) == 64
    assert align64(63) == 64
    assert align64(65) == 128
    assert align64(127) == 128
    assert align64(129) == 192


def test_align64_large_values() -> None:
    """align64 handles large values correctly."""
    assert align64(1000) == 1024
    assert align64(1023) == 1024
    assert align64(1025) == 1088


def test_metrics_identical_arrays() -> None:
    """metrics returns perfect match for identical arrays."""
    a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    b = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    max_abs, mean_abs, cos = metrics(a, b)

    assert max_abs == 0.0
    assert mean_abs == 0.0
    assert np.isclose(cos, 1.0, rtol=1e-6)


def test_metrics_different_arrays() -> None:
    """metrics computes correct distances for different arrays."""
    a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    b = np.array([1.1, 2.1, 3.1], dtype=np.float32)
    max_abs, mean_abs, cos = metrics(a, b)

    assert max_abs > 0.0
    assert mean_abs > 0.0
    assert cos > 0.9  # Should be very similar


def test_metrics_orthogonal_vectors() -> None:
    """metrics returns 0 cosine for orthogonal vectors."""
    a = np.array([1.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 1.0], dtype=np.float32)
    _, _, cos = metrics(a, b)

    assert np.isclose(cos, 0.0, atol=1e-6)


def test_metrics_opposite_vectors() -> None:
    """metrics returns -1 cosine for opposite vectors."""
    a = np.array([1.0, 2.0], dtype=np.float32)
    b = np.array([-1.0, -2.0], dtype=np.float32)
    _, _, cos = metrics(a, b)

    assert np.isclose(cos, -1.0, rtol=1e-6)


def test_metrics_large_arrays() -> None:
    """metrics handles large arrays efficiently."""
    a = np.random.randn(1000).astype(np.float32)
    b = a + np.random.randn(1000).astype(np.float32) * 0.01
    max_abs, mean_abs, cos = metrics(a, b)

    assert max_abs > 0.0
    assert mean_abs > 0.0
    assert cos > 0.9


def test_metrics_dtype_conversion() -> None:
    """metrics converts to float64 for precision."""
    a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    b = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    max_abs, mean_abs, cos = metrics(a, b)

    # Results should be Python floats
    assert isinstance(max_abs, float)
    assert isinstance(mean_abs, float)
    assert isinstance(cos, float)
