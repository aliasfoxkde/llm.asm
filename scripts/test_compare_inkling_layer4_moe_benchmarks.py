#!/usr/bin/env python3
"""Tests for compare_inkling_layer4_moe_benchmarks constants and comparison."""

from __future__ import annotations

import json
from pathlib import Path

from compare_inkling_layer4_moe_benchmarks import EXACT_FIELDS, compare


def _manifest() -> dict:
    data: dict = {group: {} for group in ("model", "source", "execution")}
    for group, name in EXACT_FIELDS:
        data[group][name] = {
            ("execution", "worker_threads"): 1,
            ("execution", "cuda_visible_devices"): "empty",
        }.get((group, name), "same")
    data["source"]["dirty_tree_at_measurement"] = False
    data["parity_max_abs"] = {
        "gate_up": 0.0,
        "situ": 0.0,
        "down": 0.0,
        "weighted": 0.0,
        "output": 0.0,
    }
    data["throughput"] = {"routes_per_second": 10.0, "graph_positions_per_second": 20.0}
    return data


def test_exact_fields_structure() -> None:
    """EXACT_FIELDS is a tuple of tuples."""
    assert isinstance(EXACT_FIELDS, tuple)
    assert len(EXACT_FIELDS) > 0
    for field in EXACT_FIELDS:
        assert isinstance(field, tuple)
        assert len(field) == 2
        group, name = field
        assert isinstance(group, str)
        assert isinstance(name, str)


def test_compare_accepts_matching_manifests(tmp_path: Path) -> None:
    local_path = tmp_path / "local.json"
    remote_path = tmp_path / "remote.json"
    local_path.write_text(json.dumps(_manifest()))
    remote_path.write_text(json.dumps(_manifest()))
    result = compare(local_path, remote_path)
    assert result["result"].startswith("PASS")
    assert result["parity_tolerance"] == 1e-3


def test_compare_rejects_differing_exact_field(tmp_path: Path) -> None:
    local_path = tmp_path / "local.json"
    remote_path = tmp_path / "remote.json"
    remote = _manifest()
    remote["model"]["sha256"] = "different"
    local_path.write_text(json.dumps(_manifest()))
    remote_path.write_text(json.dumps(remote))
    try:
        compare(local_path, remote_path)
    except ValueError as error:
        assert "model.sha256" in str(error)
    else:
        raise AssertionError("expected ValueError")


def test_compare_rejects_multi_worker_execution(tmp_path: Path) -> None:
    local_path = tmp_path / "local.json"
    remote_path = tmp_path / "remote.json"
    local = _manifest()
    remote = _manifest()
    local["execution"]["worker_threads"] = 4
    remote["execution"]["worker_threads"] = 4
    local_path.write_text(json.dumps(local))
    remote_path.write_text(json.dumps(remote))
    try:
        compare(local_path, remote_path)
    except ValueError as error:
        assert "one worker" in str(error)
    else:
        raise AssertionError("expected ValueError")


def test_compare_rejects_parity_over_tolerance(tmp_path: Path) -> None:
    local_path = tmp_path / "local.json"
    remote_path = tmp_path / "remote.json"
    remote = _manifest()
    remote["parity_max_abs"]["output"] = 2e-3
    local_path.write_text(json.dumps(_manifest()))
    remote_path.write_text(json.dumps(remote))
    try:
        compare(local_path, remote_path)
    except ValueError as error:
        assert "parity exceeded" in str(error)
    else:
        raise AssertionError("expected ValueError")
