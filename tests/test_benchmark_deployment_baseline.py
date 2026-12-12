#!/usr/bin/env python3
"""Tests for benchmark_deployment_baseline.py"""

import json
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from benchmark_deployment_baseline import DEPLOYMENT_CONFIGS, run_deployment_baseline  # noqa: E402


WORKLOAD = {"input_tokens": 128, "requested_output_tokens": 128, "concurrency": 1}


def test_deployment_configs_has_expected_modes():
    """All four documented deployment modes are defined."""
    assert set(DEPLOYMENT_CONFIGS.keys()) == {
        "native_tuned",
        "native_portable",
        "container",
        "vm",
    }


def test_run_deployment_baseline_valid_modes():
    """Valid modes produce a baseline with the expected structure."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir) / "out"
        model_path = Path(tmpdir) / "model.gguf"
        model_path.write_text("fake model")

        baseline = run_deployment_baseline(
            host="test-host",
            model_path=model_path,
            workload=WORKLOAD,
            deployment_modes=["native_tuned", "native_portable"],
            runs_per_mode=2,
            output_dir=output_dir,
        )

        assert baseline["host"] == "test-host"
        assert baseline["model"] == str(model_path)
        assert baseline["workload"] == WORKLOAD
        assert len(baseline["deployment_modes"]) == 2

        for mode_result in baseline["deployment_modes"]:
            assert mode_result["mode"] in DEPLOYMENT_CONFIGS
            assert len(mode_result["runs"]) == 2
            assert mode_result["config"] == DEPLOYMENT_CONFIGS[mode_result["mode"]]


def test_run_deployment_baseline_runs_per_mode():
    """runs_per_mode controls the number of run entries per mode."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir) / "out"
        model_path = Path(tmpdir) / "model.gguf"
        model_path.write_text("fake model")

        baseline = run_deployment_baseline(
            host="h",
            model_path=model_path,
            workload=WORKLOAD,
            deployment_modes=["container"],
            runs_per_mode=5,
            output_dir=output_dir,
        )

        assert len(baseline["deployment_modes"][0]["runs"]) == 5
        run_ids = [r["run_id"] for r in baseline["deployment_modes"][0]["runs"]]
        assert run_ids == [
            "container-run-1",
            "container-run-2",
            "container-run-3",
            "container-run-4",
            "container-run-5",
        ]


def test_run_deployment_baseline_unknown_mode_skipped():
    """Unknown deployment modes are skipped, not fatal."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir) / "out"
        model_path = Path(tmpdir) / "model.gguf"
        model_path.write_text("fake model")

        baseline = run_deployment_baseline(
            host="h",
            model_path=model_path,
            workload=WORKLOAD,
            deployment_modes=["native_tuned", "does_not_exist"],
            runs_per_mode=1,
            output_dir=output_dir,
        )

        # Only the valid mode is recorded
        assert len(baseline["deployment_modes"]) == 1
        assert baseline["deployment_modes"][0]["mode"] == "native_tuned"


def test_run_deployment_baseline_writes_file():
    """baseline.json is written to the output directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir) / "out"
        model_path = Path(tmpdir) / "model.gguf"
        model_path.write_text("fake model")

        run_deployment_baseline(
            host="h",
            model_path=model_path,
            workload=WORKLOAD,
            deployment_modes=["vm"],
            runs_per_mode=1,
            output_dir=output_dir,
        )

        baseline_path = output_dir / "baseline.json"
        assert baseline_path.exists()

        written = json.loads(baseline_path.read_text())
        assert written["host"] == "h"
        assert len(written["deployment_modes"]) == 1


def test_run_deployment_baseline_creates_parent_dirs():
    """Output directory is created if it does not exist."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir) / "nested" / "deep" / "out"
        model_path = Path(tmpdir) / "model.gguf"
        model_path.write_text("fake model")

        run_deployment_baseline(
            host="h",
            model_path=model_path,
            workload=WORKLOAD,
            deployment_modes=["native_tuned"],
            runs_per_mode=1,
            output_dir=output_dir,
        )

        assert (output_dir / "baseline.json").exists()


def test_run_deployment_baseline_default_runs():
    """Default runs_per_mode is 3."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir) / "out"
        model_path = Path(tmpdir) / "model.gguf"
        model_path.write_text("fake model")

        baseline = run_deployment_baseline(
            host="h",
            model_path=model_path,
            workload=WORKLOAD,
            deployment_modes=["native_tuned"],
            output_dir=output_dir,
        )

        assert len(baseline["deployment_modes"][0]["runs"]) == 3


def test_deployment_baseline_main_missing_args(monkeypatch):
    """main() exits 1 with fewer than 4 arguments."""
    from benchmark_deployment_baseline import main

    monkeypatch.setattr(sys, "argv", ["benchmark_deployment_baseline.py"])
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 1


def test_deployment_baseline_main_missing_model(monkeypatch, tmp_path):
    """main() exits 2 when model path does not exist."""
    from benchmark_deployment_baseline import main

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_deployment_baseline.py",
            "test-host",
            str(tmp_path / "nonexistent.gguf"),
            str(tmp_path / "out"),
        ],
    )
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 2


def test_deployment_baseline_main_success(monkeypatch, tmp_path):
    """main() runs the baseline for valid arguments."""
    from benchmark_deployment_baseline import main

    model = tmp_path / "model.gguf"
    model.write_text("fake model")
    output_dir = tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_deployment_baseline.py",
            "test-host",
            str(model),
            str(output_dir),
            "native_tuned",
        ],
    )
    main()
    assert (output_dir / "baseline.json").exists()
