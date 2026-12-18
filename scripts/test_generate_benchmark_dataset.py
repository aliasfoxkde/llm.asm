#!/usr/bin/env python3
"""Tests for generate_benchmark_dataset constants and dataset generation."""

from __future__ import annotations

import json
from pathlib import Path

from generate_benchmark_dataset import RUN_ID_RE, generate_dataset


def test_run_id_re_pattern() -> None:
    """RUN_ID_RE is a compiled regex pattern."""
    assert hasattr(RUN_ID_RE, "match")
    assert hasattr(RUN_ID_RE, "search")


def _manifest(run_id: str, trust: str) -> dict:
    return {
        "run_id": run_id,
        "created_at": "2026-12-18T00:00:00+00:00",
        "validation": {"trust_label": trust},
    }


def test_generate_dataset_filters_by_trust_and_dedupes(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "a.json").write_text(json.dumps(_manifest("run-a", "protocol-valid")))
    (input_dir / "b.json").write_text(json.dumps(_manifest("run-b", "submitted")))
    (input_dir / "c.json").write_text(json.dumps(_manifest("run-a", "reproduced")))
    output_dir = tmp_path / "output"
    dataset = generate_dataset(input_dir, output_dir)
    assert dataset["record_count"] == 1
    assert dataset["records"][0]["run_id"] == "run-a"
    assert dataset["records"][0]["trust_label"] == "reproduced"
    written = json.loads((output_dir / "dataset.json").read_text())
    assert written["record_count"] == 1
    assert (output_dir / "index.json").exists()


def test_generate_dataset_empty_input(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output_dir = tmp_path / "output"
    dataset = generate_dataset(input_dir, output_dir)
    assert dataset["record_count"] == 0
    assert dataset["records"] == []
