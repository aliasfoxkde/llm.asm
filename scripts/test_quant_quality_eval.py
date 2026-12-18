#!/usr/bin/env python3
"""Tests for quant_quality_eval comparison helpers."""

from __future__ import annotations

import numpy as np
from quant_quality_eval import compare, log_softmax


def test_log_softmax_single_value() -> None:
    """log_softmax computes element-wise log softmax."""
    values = np.array([5.0], dtype=np.float32)
    result = log_softmax(values)
    # For single value: x - max - log(sum(exp(x - max))) = 5 - 5 - log(1) = 0
    assert np.isclose(result[0], 0.0, rtol=1e-6)


def test_log_softmax_two_values() -> None:
    """log_softmax computes element-wise log softmax."""
    values = np.array([1.0, 2.0], dtype=np.float32)
    result = log_softmax(values)
    # max = 2, exp(x - max) = [exp(-1), exp(0)] = [0.368, 1.0]
    # sum = 1.368, log(sum) = 0.313
    # result = [1 - 2 - 0.313, 2 - 2 - 0.313] = [-1.313, -0.313]
    assert result.shape == (2,)
    assert np.isfinite(result).all()


def test_log_softmax_dtype_conversion() -> None:
    """log_softmax converts to float64 for precision."""
    values = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    result = log_softmax(values)
    assert result.dtype == np.float64


def test_compare_identical_arrays() -> None:
    """compare returns perfect match for identical arrays."""
    reference = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    candidate = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    result = compare(reference, candidate)

    assert result["max_abs_error"] == 0.0
    assert result["mean_abs_error"] == 0.0
    assert result["rmse"] == 0.0
    assert np.isclose(result["cosine"], 1.0, rtol=1e-6)
    assert result["top1_match"] is True
    assert result["top5_overlap"] == 3


def test_compare_different_arrays() -> None:
    """compare computes metrics for different arrays."""
    reference = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    candidate = np.array([1.1, 2.1, 3.1], dtype=np.float32)
    result = compare(reference, candidate)

    assert result["max_abs_error"] > 0.0
    assert result["mean_abs_error"] > 0.0
    assert result["rmse"] > 0.0
    assert result["cosine"] > 0.9  # Should be very similar
    assert result["top1_match"] is True  # Same argmax
    assert result["top5_overlap"] == 3


def test_compare_different_top1() -> None:
    """compare detects different top-1 predictions."""
    reference = np.array([1.0, 5.0, 3.0], dtype=np.float32)
    candidate = np.array([5.0, 1.0, 3.0], dtype=np.float32)
    result = compare(reference, candidate)

    assert result["top1_match"] is False


def test_compare_returns_all_keys() -> None:
    """compare returns dictionary with all expected keys."""
    reference = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    candidate = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    result = compare(reference, candidate)

    expected_keys = {
        "max_abs_error",
        "mean_abs_error",
        "rmse",
        "cosine",
        "kl_reference_to_candidate",
        "top1_match",
        "top5_overlap",
    }
    assert set(result.keys()) == expected_keys


def test_compare_kl_divergence() -> None:
    """compare computes KL divergence correctly."""
    reference = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    candidate = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    result = compare(reference, candidate)

    # KL divergence of identical distributions should be 0
    assert np.isclose(result["kl_reference_to_candidate"], 0.0, atol=1e-6)


def test_compare_large_arrays() -> None:
    """compare handles large arrays efficiently."""
    reference = np.random.randn(1000).astype(np.float32)
    candidate = reference + np.random.randn(1000).astype(np.float32) * 0.01
    result = compare(reference, candidate)

    assert result["max_abs_error"] > 0.0
    assert result["cosine"] > 0.9
    assert result["top5_overlap"] >= 0
