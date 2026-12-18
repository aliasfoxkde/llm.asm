#!/usr/bin/env python3
"""Tests for generate_runtime_dashboard telemetry dashboard generator."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from generate_runtime_dashboard import (
    DashboardData,
    Measurement,
    _backend_class,
    _device_label,
    _fmt,
    _load_json,
    _median,
    parse_calibration,
    parse_search,
)


def test_median_empty_list() -> None:
    """_median returns 0.0 for empty list."""
    assert _median([]) == 0.0


def test_median_odd_count() -> None:
    """_median returns middle value for odd count."""
    assert _median([1.0, 3.0, 2.0]) == 2.0


def test_median_even_count() -> None:
    """_median returns average of two middle values for even count."""
    assert _median([1.0, 2.0, 3.0, 4.0]) == 2.5


def test_median_single_value() -> None:
    """_median returns the single value."""
    assert _median([42.0]) == 42.0


def test_load_json_valid_dict() -> None:
    """_load_json returns dict for valid JSON object."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tmp:
        json.dump({"key": "value"}, tmp)
        tmp_path = Path(tmp.name)

    try:
        result = _load_json(tmp_path)
        assert result == {"key": "value"}
    finally:
        tmp_path.unlink(missing_ok=True)


def test_load_json_invalid_json() -> None:
    """_load_json returns None for invalid JSON."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tmp:
        tmp.write("{invalid json}")
        tmp_path = Path(tmp.name)

    try:
        result = _load_json(tmp_path)
        assert result is None
    finally:
        tmp_path.unlink(missing_ok=True)


def test_load_json_non_dict() -> None:
    """_load_json returns None for JSON that's not a dict."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tmp:
        json.dump([1, 2, 3], tmp)
        tmp_path = Path(tmp.name)

    try:
        result = _load_json(tmp_path)
        assert result is None
    finally:
        tmp_path.unlink(missing_ok=True)


def test_load_json_missing_file() -> None:
    """_load_json returns None for missing file."""
    result = _load_json(Path("/nonexistent/file.json"))
    assert result is None


def test_device_label_with_gpu() -> None:
    """_device_label extracts GPU name from preflight capabilities."""
    candidate: dict[str, object] = {
        "preflight": {"detected_capabilities": {"gpus": [{"name": "RTX 5060 Ti"}]}}
    }
    assert _device_label(candidate) == "RTX 5060 Ti"


def test_device_label_without_gpu() -> None:
    """_device_label returns None when no GPU present."""
    candidate: dict[str, object] = {"preflight": {"detected_capabilities": {"gpus": []}}}
    assert _device_label(candidate) is None


def test_device_label_missing_preflight() -> None:
    """_device_label returns None when preflight missing."""
    candidate: dict[str, object] = {}
    assert _device_label(candidate) is None


def test_device_label_invalid_gpu_name() -> None:
    """_device_label returns None when GPU name is not a string."""
    candidate: dict[str, object] = {
        "preflight": {"detected_capabilities": {"gpus": [{"name": 123}]}}
    }
    assert _device_label(candidate) is None


def test_parse_calibration_valid() -> None:
    """parse_calibration extracts measurements from valid calibration.json."""
    with tempfile.TemporaryDirectory() as td:
        repo_root = Path(td)
        evidence = repo_root / "docs" / "history" / "evidence"
        evidence.mkdir(parents=True)

        cal_path = evidence / "calibration.json"
        cal_path.write_text(
            json.dumps(
                {
                    "captured_at_utc": "2026-12-18T12:00:00Z",
                    "candidates": [
                        {
                            "backend": "cpu",
                            "threads": 4,
                            "prefill_tokens_per_second": {"median": 100.0},
                            "decode_tokens_per_second": {"median": 50.0},
                            "runs": [
                                {"wall_seconds": 1.0, "process_cpu_percent": 80.0},
                                {"wall_seconds": 1.2, "process_cpu_percent": 85.0},
                            ],
                            "token_sequences_consistent": True,
                        }
                    ],
                }
            )
        )

        result = parse_calibration(cal_path, repo_root)
        assert len(result) == 1
        assert result[0].backend == "cpu"
        assert result[0].threads == 4
        assert result[0].prefill_tps == 100.0
        assert result[0].decode_tps == 50.0
        assert result[0].wall_seconds == 1.1  # median of 1.0 and 1.2
        assert result[0].cpu_percent == 82.5  # median of 80.0 and 85.0
        assert result[0].valid is True


def test_parse_calibration_missing_file() -> None:
    """parse_calibration returns empty list for missing file."""
    result = parse_calibration(Path("/nonexistent/calibration.json"), Path("/tmp"))
    assert result == []


def test_parse_calibration_empty_candidates() -> None:
    """parse_calibration returns empty list when no candidates."""
    with tempfile.TemporaryDirectory() as td:
        repo_root = Path(td)
        cal_path = repo_root / "calibration.json"
        cal_path.write_text(json.dumps({"candidates": []}))

        result = parse_calibration(cal_path, repo_root)
        assert result == []


def test_parse_search_valid() -> None:
    """parse_search extracts measurements from valid search.json."""
    with tempfile.TemporaryDirectory() as td:
        repo_root = Path(td)
        search_path = repo_root / "search.json"
        search_path.write_text(
            json.dumps(
                {
                    "captured_at_utc": "2026-12-18T12:00:00Z",
                    "candidates": [
                        {
                            "threads": 8,
                            "preflight": {"detected_capabilities": {"gpus": [{"name": "V100"}]}},
                            "measurements": [
                                {
                                    "valid": True,
                                    "prefill_tokens_per_second": 200.0,
                                    "decode_tokens_per_second": 100.0,
                                    "wall_seconds": 0.5,
                                    "process_cpu_percent": 90.0,
                                }
                            ],
                        }
                    ],
                }
            )
        )

        result = parse_search(search_path, repo_root)
        assert len(result) == 1
        assert result[0].backend == "cuda-volta"
        assert result[0].threads == 8
        assert result[0].device == "V100"
        assert result[0].prefill_tps == 200.0
        assert result[0].decode_tps == 100.0


def test_parse_search_invalid_measurement() -> None:
    """parse_search skips invalid measurements."""
    with tempfile.TemporaryDirectory() as td:
        repo_root = Path(td)
        search_path = repo_root / "search.json"
        search_path.write_text(
            json.dumps(
                {
                    "candidates": [
                        {
                            "threads": 4,
                            "measurements": [
                                {"valid": False, "prefill_tokens_per_second": 100.0},
                                {"valid": True, "prefill_tokens_per_second": 200.0},
                            ],
                        }
                    ]
                }
            )
        )

        result = parse_search(search_path, repo_root)
        assert len(result) == 1
        assert result[0].prefill_tps == 200.0


def test_backend_class_cpu() -> None:
    """_backend_class returns 'cpu' for CPU backends."""
    assert _backend_class("cpu") == "cpu"
    assert _backend_class("scalar") == "cpu"


def test_backend_class_gpu() -> None:
    """_backend_class returns 'gpu' for GPU backends."""
    assert _backend_class("cuda") == "gpu"
    assert _backend_class("cuda-volta") == "gpu"
    assert _backend_class("gpu") == "gpu"


def test_fmt_none() -> None:
    """_fmt returns em dash for None."""
    assert _fmt(None) == "—"


def test_fmt_with_value() -> None:
    """_fmt formats float with 2 decimal places."""
    assert _fmt(1.23456) == "1.23"
    assert _fmt(100.0, suffix=" tps") == "100.00 tps"


def test_measurement_dataclass() -> None:
    """Measurement dataclass stores all fields correctly."""
    m = Measurement(
        source="test.json",
        captured_at="2026-12-18T12:00:00Z",
        backend="cpu",
        threads=4,
        prefill_tps=100.0,
        decode_tps=50.0,
        wall_seconds=1.0,
        cpu_percent=80.0,
        device=None,
        valid=True,
    )
    assert m.source == "test.json"
    assert m.backend == "cpu"
    assert m.threads == 4
    assert m.valid is True


def test_dashboard_data_dataclass() -> None:
    """DashboardData dataclass stores measurements and artifacts."""
    data = DashboardData()
    assert data.measurements == []
    assert data.artifacts == []

    data.measurements.append(
        Measurement(
            source="test.json",
            captured_at="2026-12-18T12:00:00Z",
            backend="cpu",
            threads=4,
            prefill_tps=100.0,
            decode_tps=50.0,
            wall_seconds=1.0,
            cpu_percent=80.0,
            device=None,
            valid=True,
        )
    )
    assert len(data.measurements) == 1
