#!/usr/bin/env python3
"""Tests for benchmark_deployment_baseline constants and baseline creation."""

from __future__ import annotations

import json
from pathlib import Path

from benchmark_deployment_baseline import DEPLOYMENT_CONFIGS, run_deployment_baseline


def test_deployment_configs_structure() -> None:
    """DEPLOYMENT_CONFIGS is a dict with expected structure."""
    assert isinstance(DEPLOYMENT_CONFIGS, dict)
    assert len(DEPLOYMENT_CONFIGS) > 0
    for mode, config in DEPLOYMENT_CONFIGS.items():
        assert isinstance(mode, str)
        assert isinstance(config, dict)
        assert len(config) > 0


def test_run_deployment_baseline_writes_modes_and_runs(tmp_path: Path) -> None:
    baseline = run_deployment_baseline(
        host="test-host",
        model_path=Path("model.gguf"),
        workload={"prompt": "hi"},
        deployment_modes=["native_tuned", "native_portable", "unknown_mode"],
        output_dir=tmp_path,
        runs_per_mode=2,
    )
    assert len(baseline["deployment_modes"]) == 2
    for mode_result in baseline["deployment_modes"]:
        assert len(mode_result["runs"]) == 2
        assert mode_result["config"] == DEPLOYMENT_CONFIGS[mode_result["mode"]]
    written = json.loads((tmp_path / "baseline.json").read_text())
    assert written["host"] == "test-host"
    assert written["workload"] == {"prompt": "hi"}
