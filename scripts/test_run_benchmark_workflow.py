#!/usr/bin/env python3
"""Tests for run_benchmark_workflow imports and run_workflow function."""

from __future__ import annotations

from pathlib import Path

import pytest
import run_benchmark_workflow
from run_benchmark_workflow import run_workflow


def test_module_imports() -> None:
    """run_benchmark_workflow module can be imported."""
    assert hasattr(run_benchmark_workflow, "run_workflow")
    assert hasattr(run_benchmark_workflow, "main")


def test_run_workflow_rejects_missing_input(tmp_path: Path) -> None:
    """run_workflow raises FileNotFoundError when input JSON does not exist."""
    input_json = tmp_path / "nonexistent.json"
    output_dir = tmp_path / "output"
    dataset_dir = tmp_path / "dataset"
    with pytest.raises(FileNotFoundError):
        run_workflow(input_json, output_dir, dataset_dir)
