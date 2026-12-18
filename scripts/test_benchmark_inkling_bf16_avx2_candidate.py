#!/usr/bin/env python3
"""Tests for benchmark_inkling_bf16_avx2_candidate structure."""

from __future__ import annotations

import benchmark_inkling_bf16_avx2_candidate


def test_module_imports() -> None:
    """benchmark_inkling_bf16_avx2_candidate module can be imported."""
    assert hasattr(benchmark_inkling_bf16_avx2_candidate, "main")
