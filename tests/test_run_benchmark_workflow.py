#!/usr/bin/env python3
"""Tests for run_benchmark_workflow.py"""

import json
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from run_benchmark_workflow import run_workflow, main  # noqa: E402


FIXTURE = (
    Path(__file__).parent.parent
    / "docs"
    / "formats"
    / "fixtures"
    / "manifest-protocol-valid.json"
)


@pytest.fixture
def workflow_input():
    """Path to the protocol-valid fixture, or skip if absent."""
    if not FIXTURE.exists():
        pytest.skip("protocol-valid fixture not present")
    return FIXTURE


def test_run_workflow_produces_all_artifacts(workflow_input):
    """End-to-end workflow emits manifest, sanitized copy, and dataset files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir) / "out"
        dataset_dir = Path(tmpdir) / "dataset"

        run_workflow(workflow_input, output_dir, dataset_dir)

        assert (output_dir / "manifest.json").exists()
        assert (output_dir / "manifest-sanitized.json").exists()
        assert (dataset_dir / "dataset.json").exists()
        assert (dataset_dir / "index.json").exists()
        assert (dataset_dir / "provenance.json").exists()


def test_run_workflow_return_structure(workflow_input):
    """run_workflow returns manifest_path, sanitized_path and dataset."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir) / "out"
        dataset_dir = Path(tmpdir) / "dataset"

        result = run_workflow(workflow_input, output_dir, dataset_dir)

        assert result["manifest_path"] == str(output_dir / "manifest.json")
        assert result["sanitized_path"] == str(output_dir / "manifest-sanitized.json")
        assert "dataset" in result
        assert "record_count" in result["dataset"]


def test_run_workflow_includes_protocol_valid_record(workflow_input):
    """The protocol-valid input record passes the default trust filter."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir) / "out"
        dataset_dir = Path(tmpdir) / "dataset"

        result = run_workflow(workflow_input, output_dir, dataset_dir)

        # manifest.json carries trust_label=protocol-valid -> included.
        # manifest-sanitized.json has no validation field -> defaults to submitted -> excluded.
        assert result["dataset"]["record_count"] >= 1


def test_run_workflow_sanitized_strips_validation(workflow_input):
    """Sanitized manifest does not carry the validation block."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir) / "out"
        dataset_dir = Path(tmpdir) / "dataset"

        run_workflow(workflow_input, output_dir, dataset_dir)

        sanitized = json.loads((output_dir / "manifest-sanitized.json").read_text())
        assert "validation" not in sanitized


def test_main_missing_args_exits_1(monkeypatch):
    """main() exits 1 when fewer than 4 argv entries."""
    monkeypatch.setattr(sys, "argv", ["run_benchmark_workflow.py"])
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 1


def test_main_missing_input_exits_2(monkeypatch):
    """main() exits 2 when the input file does not exist."""
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_benchmark_workflow.py",
            "/nonexistent/input.json",
            "/tmp/out",
            "/tmp/dataset",
        ],
    )
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 2


def test_main_success(workflow_input, monkeypatch):
    """main() runs the workflow successfully with valid arguments."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir) / "out"
        dataset_dir = Path(tmpdir) / "dataset"

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "run_benchmark_workflow.py",
                str(workflow_input),
                str(output_dir),
                str(dataset_dir),
            ],
        )
        main()  # should not raise

        assert (output_dir / "manifest.json").exists()
        assert (dataset_dir / "dataset.json").exists()
