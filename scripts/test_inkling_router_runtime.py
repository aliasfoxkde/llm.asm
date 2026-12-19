#!/usr/bin/env python3
"""Tests for inkling_router_runtime constants and validate_router_logits function."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from inkling_router_runtime import (
    BIAS_TOLERANCE,
    BIAS_TRACE_SHA256,
    GATHER_TOLERANCE,
    GATHER_TRACE_SHA256,
    NORMALIZATION_TRACE_SHA256,
    PROBABILITY_TOLERANCE,
    PROBABILITY_TRACE_SHA256,
    ROUTER_EPSILON,
    SLOTS,
    TOLERANCE,
    TOP_K,
    TOPK_TRACE_SHA256,
    TRACE_SHA256,
    WEIGHT_SCALE_EVIDENCE_SHA256,
    validate_router_logits,
)


def test_validate_router_logits_rejects_missing_trace(tmp_path: Path) -> None:
    """validate_router_logits raises FileNotFoundError when trace does not exist."""
    root = tmp_path / "root"
    root.mkdir()
    trace = tmp_path / "nonexistent.tsv"
    activations: dict[str, np.ndarray] = {}
    weights = np.array([], dtype=np.float32)
    descriptor: dict = {}
    with pytest.raises(FileNotFoundError):
        validate_router_logits(root, trace, activations, weights, descriptor)


def test_trace_sha256_formats() -> None:
    """All trace SHA256 constants are valid hex strings."""
    for sha in (
        TRACE_SHA256,
        PROBABILITY_TRACE_SHA256,
        BIAS_TRACE_SHA256,
        TOPK_TRACE_SHA256,
        GATHER_TRACE_SHA256,
        NORMALIZATION_TRACE_SHA256,
        WEIGHT_SCALE_EVIDENCE_SHA256,
    ):
        assert len(sha) == 64
        assert all(c in "0123456789abcdef" for c in sha)


def test_slots_structure() -> None:
    """SLOTS is a tuple of strings."""
    assert isinstance(SLOTS, tuple)
    assert len(SLOTS) == 3
    for slot in SLOTS:
        assert isinstance(slot, str)
        assert len(slot) > 0


def test_tolerance_values() -> None:
    """Tolerance constants are positive floats."""
    assert isinstance(TOLERANCE, float) and TOLERANCE > 0
    assert isinstance(PROBABILITY_TOLERANCE, float) and PROBABILITY_TOLERANCE > 0
    assert isinstance(BIAS_TOLERANCE, float) and BIAS_TOLERANCE > 0
    assert isinstance(GATHER_TOLERANCE, float) and GATHER_TOLERANCE > 0


def test_top_k_value() -> None:
    """TOP_K is the expected integer."""
    assert isinstance(TOP_K, int)
    assert TOP_K == 8


def test_router_epsilon_value() -> None:
    """ROUTER_EPSILON is the expected float."""
    assert isinstance(ROUTER_EPSILON, float)
    assert ROUTER_EPSILON == 1e-20
