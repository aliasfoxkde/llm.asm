#!/usr/bin/env python3
"""Tests for audit_qwen4_t5500 constants."""

from __future__ import annotations

from audit_qwen4_t5500 import BENCHMARK_FILES, MODEL_FIELDS, PERF_FILES


def test_model_fields_structure() -> None:
    """MODEL_FIELDS is a tuple of strings."""
    assert isinstance(MODEL_FIELDS, tuple)
    assert len(MODEL_FIELDS) > 0
    for field in MODEL_FIELDS:
        assert isinstance(field, str)
        assert len(field) > 0


def test_benchmark_files_structure() -> None:
    """BENCHMARK_FILES is a tuple of strings."""
    assert isinstance(BENCHMARK_FILES, tuple)
    assert len(BENCHMARK_FILES) > 0
    for file in BENCHMARK_FILES:
        assert isinstance(file, str)
        assert len(file) > 0


def test_perf_files_structure() -> None:
    """PERF_FILES is a tuple of strings."""
    assert isinstance(PERF_FILES, tuple)
    assert len(PERF_FILES) > 0
    for file in PERF_FILES:
        assert isinstance(file, str)
        assert len(file) > 0
