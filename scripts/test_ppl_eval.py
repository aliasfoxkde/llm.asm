#!/usr/bin/env python3
"""Tests for ppl_eval perplexity evaluation helpers."""

from __future__ import annotations

import numpy as np
from ppl_eval import log_softmax_rows


def test_log_softmax_rows_single_row() -> None:
    """log_softmax_rows computes log softmax for a single row."""
    x = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    result = log_softmax_rows(x)

    # Verify shape
    assert result.shape == (1, 3)

    # Verify it's log probabilities (should sum to 1 when exponentiated)
    exp_sum = np.exp(result).sum()
    assert np.isclose(exp_sum, 1.0, rtol=1e-6)


def test_log_softmax_rows_multiple_rows() -> None:
    """log_softmax_rows computes log softmax for multiple rows."""
    x = np.array(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
        ],
        dtype=np.float32,
    )
    result = log_softmax_rows(x)

    # Verify shape
    assert result.shape == (2, 3)

    # Each row should sum to 1 when exponentiated
    for i in range(2):
        exp_sum = np.exp(result[i]).sum()
        assert np.isclose(exp_sum, 1.0, rtol=1e-6)


def test_log_softmax_rows_numerical_stability() -> None:
    """log_softmax_rows handles large values without overflow."""
    x = np.array([[1000.0, 1001.0, 1002.0]], dtype=np.float32)
    result = log_softmax_rows(x)

    # Should not produce inf or nan
    assert np.isfinite(result).all()

    # Exponentiated values should sum to 1
    exp_sum = np.exp(result).sum()
    assert np.isclose(exp_sum, 1.0, rtol=1e-6)


def test_log_softmax_rows_negative_values() -> None:
    """log_softmax_rows handles negative values."""
    x = np.array([[-1.0, -2.0, -3.0]], dtype=np.float32)
    result = log_softmax_rows(x)

    # Verify shape
    assert result.shape == (1, 3)

    # Exponentiated values should sum to 1
    exp_sum = np.exp(result).sum()
    assert np.isclose(exp_sum, 1.0, rtol=1e-6)


def test_log_softmax_rows_mixed_values() -> None:
    """log_softmax_rows handles mixed positive and negative values."""
    x = np.array([[-10.0, 0.0, 10.0]], dtype=np.float32)
    result = log_softmax_rows(x)

    # Verify shape
    assert result.shape == (1, 3)

    # Exponentiated values should sum to 1
    exp_sum = np.exp(result).sum()
    assert np.isclose(exp_sum, 1.0, rtol=1e-6)


def test_log_softmax_rows_uniform_distribution() -> None:
    """log_softmax_rows produces uniform distribution for equal inputs."""
    x = np.array([[1.0, 1.0, 1.0]], dtype=np.float32)
    result = log_softmax_rows(x)

    # All values should be equal
    assert np.allclose(result[0], result[0, 0])

    # Each value should be log(1/3)
    expected = np.log(1.0 / 3.0)
    assert np.allclose(result[0], expected, rtol=1e-6)


def test_log_softmax_rows_preserves_ordering() -> None:
    """log_softmax_rows preserves the ordering of input values."""
    x = np.array([[1.0, 3.0, 2.0]], dtype=np.float32)
    result = log_softmax_rows(x)

    # Input ordering: 1 < 2 < 3
    # Output ordering should be preserved
    assert result[0, 0] < result[0, 2] < result[0, 1]


def test_log_softmax_rows_dtype_conversion() -> None:
    """log_softmax_rows converts to float64 for precision."""
    x = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    result = log_softmax_rows(x)

    # Result should be float64
    assert result.dtype == np.float64
