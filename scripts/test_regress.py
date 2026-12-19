#!/usr/bin/env python3
"""Tests for regress constants and lp function."""

from __future__ import annotations

import numpy as np
from regress import GOLDEN, PROMPTS, ROOT, lp


def test_root_path() -> None:
    """ROOT is a non-empty string."""
    assert isinstance(ROOT, str)
    assert len(ROOT) > 0


def test_golden_path() -> None:
    """GOLDEN is a non-empty string."""
    assert isinstance(GOLDEN, str)
    assert len(GOLDEN) > 0


def test_prompts_structure() -> None:
    """PROMPTS is a dict with expected keys."""
    assert isinstance(PROMPTS, dict)
    assert "chat_short" in PROMPTS
    assert "chat_think" in PROMPTS
    assert "raw" in PROMPTS
    assert "long" in PROMPTS
    for _key, value in PROMPTS.items():
        assert isinstance(value, list)
        assert len(value) > 0


def test_lp_computes_log_softmax() -> None:
    """lp computes log-sum-exp transformation."""
    x = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    result = lp(x)
    assert result.shape == (3,)
    assert np.isfinite(result).all()
    # Verify it's log probabilities (should sum to 1 when exponentiated)
    exp_sum = np.exp(result).sum()
    assert np.isclose(exp_sum, 1.0, rtol=1e-6)
