#!/usr/bin/env python3
"""Tests for verify_train_ref constants."""

from __future__ import annotations

import numpy as np
from verify_train_ref import compute_lr_ref, tensor_metrics


def test_compute_lr_ref_warmup() -> None:
    """compute_lr_ref returns a float during warmup."""
    result = compute_lr_ref(step=0, total_steps=100, warmup_steps=10, max_lr=1e-3)
    assert isinstance(result, float)
    assert result > 0


def test_compute_lr_ref_decay() -> None:
    """compute_lr_ref returns a float after warmup."""
    result = compute_lr_ref(step=50, total_steps=100, warmup_steps=10, max_lr=1e-3)
    assert isinstance(result, float)
    assert result > 0


def test_tensor_metrics_identical_arrays() -> None:
    """tensor_metrics returns zero diff and cosine 1.0 for identical arrays."""
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([1.0, 2.0, 3.0])
    max_abs, mean_abs, cos = tensor_metrics(a, b)
    assert max_abs == 0.0
    assert mean_abs == 0.0
    assert cos == 1.0


def test_tensor_metrics_different_arrays() -> None:
    """tensor_metrics computes correct diff and cosine for different arrays."""
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])
    max_abs, mean_abs, cos = tensor_metrics(a, b)
    assert max_abs == 1.0
    assert mean_abs == 1.0
    assert abs(cos) < 1e-6  # orthogonal vectors


def test_tensor_metrics_zero_vectors() -> None:
    """tensor_metrics handles zero vectors correctly."""
    a = np.array([0.0, 0.0])
    b = np.array([0.0, 0.0])
    max_abs, mean_abs, cos = tensor_metrics(a, b)
    assert max_abs == 0.0
    assert mean_abs == 0.0
    assert cos == 1.0  # both zero -> cosine 1.0


def test_tensor_metrics_dtype_conversion() -> None:
    """tensor_metrics converts to float64 for precision."""
    a = np.array([1, 2, 3], dtype=np.float32)
    b = np.array([1, 2, 3], dtype=np.float32)
    max_abs, mean_abs, cos = tensor_metrics(a, b)
    assert max_abs == 0.0
    assert mean_abs == 0.0
    assert cos == 1.0
