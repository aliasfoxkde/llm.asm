#!/usr/bin/env python3
"""Tests for gguf_iq4_nl constants."""

from __future__ import annotations

import numpy as np
from gguf_iq4_nl import BLOCK_BYTES, KVALUES_IQ4NL, QK4_NL


def test_qk4_nl_value() -> None:
    """QK4_NL is the expected integer."""
    assert isinstance(QK4_NL, int)
    assert QK4_NL == 32


def test_block_bytes_value() -> None:
    """BLOCK_BYTES is the expected integer."""
    assert isinstance(BLOCK_BYTES, int)
    assert BLOCK_BYTES == 18


def test_kvalues_iq4nl_structure() -> None:
    """KVALUES_IQ4NL is a numpy array of int8."""
    assert isinstance(KVALUES_IQ4NL, np.ndarray)
    assert KVALUES_IQ4NL.dtype == np.int8
    assert len(KVALUES_IQ4NL) == 16
