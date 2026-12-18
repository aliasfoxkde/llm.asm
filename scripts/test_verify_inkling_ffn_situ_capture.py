#!/usr/bin/env python3
"""Tests for verify_inkling_ffn_situ_capture constants."""

from __future__ import annotations

import numpy as np
from verify_inkling_ffn_situ_capture import (
    BETA,
    EXPERTS,
    GATE_UP_WIDTH,
    LINEAR_BETA,
    SLOTS,
    TOKENS,
)


def test_slots_structure() -> None:
    """SLOTS is a tuple of strings."""
    assert isinstance(SLOTS, tuple)
    assert len(SLOTS) == 3
    for slot in SLOTS:
        assert isinstance(slot, str)


def test_dimension_constants() -> None:
    """Dimension constants are positive integers."""
    assert isinstance(TOKENS, int) and TOKENS > 0
    assert isinstance(EXPERTS, int) and EXPERTS > 0
    assert isinstance(GATE_UP_WIDTH, int) and GATE_UP_WIDTH > 0


def test_beta_values() -> None:
    """BETA and LINEAR_BETA are the expected float32 values."""
    assert isinstance(BETA, np.float32)
    assert BETA == np.float32(4.0)
    assert isinstance(LINEAR_BETA, np.float32)
    assert LINEAR_BETA == np.float32(25.0)
