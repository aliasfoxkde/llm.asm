#!/usr/bin/env python3
"""Tests for run_benchmark_workflow imports."""

from __future__ import annotations

import run_benchmark_workflow


def test_module_imports() -> None:
    """run_benchmark_workflow module can be imported."""
    assert hasattr(run_benchmark_workflow, "run_workflow")
    assert hasattr(run_benchmark_workflow, "main")
