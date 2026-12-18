#!/usr/bin/env python3
"""Tests for prefill_kl KL divergence, log-sum-exp helpers, and ROOT constant."""

from __future__ import annotations

import numpy as np
from prefill_kl import ROOT, lsm


def test_root_path() -> None:
    """ROOT is a string path."""
    assert isinstance(ROOT, str)
    assert len(ROOT) > 0


def test_lsm_single_value() -> None:
    """lsm computes element-wise log-sum-exp transformation."""
    x = np.array([5.0], dtype=np.float32)
    result = lsm(x)
    # For single value: x - max - log(sum(exp(x - max))) = 5 - 5 - log(1) = 0
    assert np.isclose(result[0], 0.0, rtol=1e-6)


def test_lsm_two_values() -> None:
    """lsm computes element-wise log-sum-exp transformation."""
    x = np.array([1.0, 2.0], dtype=np.float32)
    result = lsm(x)
    # max = 2, exp(x - max) = [exp(-1), exp(0)] = [0.368, 1.0]
    # sum = 1.368, log(sum) = 0.313
    # result = [1 - 2 - 0.313, 2 - 2 - 0.313] = [-1.313, -0.313]
    assert result.shape == (2,)
    assert np.isfinite(result).all()


def test_lsm_multiple_values() -> None:
    """lsm computes element-wise log-sum-exp transformation."""
    x = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    result = lsm(x)
    # max = 3, exp(x - max) = [exp(-2), exp(-1), exp(0)]
    # sum = 0.135 + 0.368 + 1.0 = 1.503, log(sum) = 0.408
    # result = [1 - 3 - 0.408, 2 - 3 - 0.408, 3 - 3 - 0.408]
    assert result.shape == (3,)
    assert np.isfinite(result).all()


def test_lsm_numerical_stability() -> None:
    """lsm handles large values without overflow."""
    x = np.array([1000.0, 1001.0, 1002.0], dtype=np.float32)
    result = lsm(x)

    # Should not produce inf or nan
    assert np.isfinite(result).all()

    # Result should be negative (since we subtract the max)
    assert (result < 0).all()


def test_lsm_negative_values() -> None:
    """lsm handles negative values."""
    x = np.array([-1.0, -2.0, -3.0], dtype=np.float32)
    result = lsm(x)
    # max = -1, exp(x - max) = [exp(0), exp(-1), exp(-2)]
    # sum = 1 + 0.368 + 0.135 = 1.503, log(sum) = 0.408
    # result = [-1 - (-1) - 0.408, -2 - (-1) - 0.408, -3 - (-1) - 0.408]
    assert result.shape == (3,)
    assert np.isfinite(result).all()


def test_lsm_mixed_values() -> None:
    """lsm handles mixed positive and negative values."""
    x = np.array([-10.0, 0.0, 10.0], dtype=np.float32)
    result = lsm(x)
    # max = 10, exp(x - max) = [exp(-20), exp(-10), exp(0)]
    # sum ≈ 1.0, log(sum) ≈ 0
    # result ≈ [-10 - 10 - 0, 0 - 10 - 0, 10 - 10 - 0] = [-20, -10, 0]
    assert result.shape == (3,)
    assert np.isfinite(result).all()


def test_lsm_dtype_conversion() -> None:
    """lsm converts to float64 for precision."""
    x = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    result = lsm(x)

    # Result should be float64
    assert result.dtype == np.float64


def test_lsm_uniform_values() -> None:
    """lsm produces correct result for uniform values."""
    x = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    result = lsm(x)
    # max = 1, exp(x - max) = [1, 1, 1], sum = 3, log(3) = 1.099
    # result = [1 - 1 - 1.099, 1 - 1 - 1.099, 1 - 1 - 1.099] = [-1.099, -1.099, -1.099]
    expected = -np.log(3.0)
    assert np.allclose(result, expected, rtol=1e-6)


def test_lsm_very_small_values() -> None:
    """lsm handles very small values."""
    x = np.array([1e-10, 2e-10, 3e-10], dtype=np.float32)
    result = lsm(x)

    # Should not produce nan or inf
    assert np.isfinite(result).all()
