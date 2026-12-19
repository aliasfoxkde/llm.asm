#!/usr/bin/env python3
"""Tests for verify_inkling_payload_range constants."""

from __future__ import annotations

from verify_inkling_payload_range import sample_tensor


def test_sample_tensor_callable() -> None:
    """sample_tensor is callable."""
    assert callable(sample_tensor)
