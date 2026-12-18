#!/usr/bin/env python3
"""Tests for bench_kernels structure."""

from __future__ import annotations

import bench_kernels


def test_module_imports() -> None:
    """bench_kernels module can be imported."""
    assert hasattr(bench_kernels, "Timer")
    assert hasattr(bench_kernels, "launcher")
    assert hasattr(bench_kernels, "main")


def test_timer_class_structure() -> None:
    """Timer class has expected methods."""
    assert hasattr(bench_kernels.Timer, "time")
