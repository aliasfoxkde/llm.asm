#!/usr/bin/env python3
"""Tests for the P1.436 local/T5500 FFN validation comparison."""

import json
import sys
from pathlib import Path

sys.path.insert(0, "scripts")

from compare_inkling_layer4_moe_ffn_validation import IDENTITY_FIELDS, MAX_ERROR, compare

STAGES = {
    "gate_up_max_abs": 1e-6,
    "situ_max_abs": 2e-6,
    "down_max_abs": 3e-6,
    "weighted_max_abs": 4e-6,
    "moe_output_max_abs": 5e-6,
}


def _record(**overrides):
    record: dict[str, object] = {field: f"value-{field}" for field in IDENTITY_FIELDS}
    record["intermediate_max_absolute_errors"] = dict(STAGES)
    record.update(overrides)
    return record


def _write(tmp_path: Path, name: str, record: dict) -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def test_matching_records_pass(tmp_path):
    local = _write(tmp_path, "local.json", _record())
    remote = _write(tmp_path, "remote.json", _record())
    result = compare(local, remote)
    assert result["result"].startswith("PASS")
    assert result["tolerance"] == MAX_ERROR
    assert result["max_absolute_error"]["local"] == max(STAGES.values())
    assert result["max_absolute_error"]["t5500"] == max(STAGES.values())


def test_identity_mismatch_rejected(tmp_path):
    local = _write(tmp_path, "local.json", _record())
    remote = _write(tmp_path, "remote.json", _record(model_sha256="different"))
    try:
        compare(local, remote)
    except ValueError as exc:
        assert "model_sha256" in str(exc)
    else:
        raise AssertionError("identity mismatch was not rejected")


def test_stage_inventory_mismatch_rejected(tmp_path):
    local = _write(tmp_path, "local.json", _record())
    remote = _write(
        tmp_path,
        "remote.json",
        _record(intermediate_max_absolute_errors={"gate_up_max_abs": 1e-6}),
    )
    try:
        compare(local, remote)
    except ValueError as exc:
        assert "stage inventory" in str(exc)
    else:
        raise AssertionError("stage inventory mismatch was not rejected")


def test_error_above_tolerance_rejected(tmp_path):
    local = _write(tmp_path, "local.json", _record())
    remote = _write(
        tmp_path,
        "remote.json",
        _record(
            intermediate_max_absolute_errors={
                **STAGES,
                "down_max_abs": MAX_ERROR * 2,
            }
        ),
    )
    try:
        compare(local, remote)
    except ValueError as exc:
        assert "exceeds" in str(exc)
    else:
        raise AssertionError("out-of-tolerance error was not rejected")


def test_negative_error_rejected(tmp_path):
    local = _write(tmp_path, "local.json", _record())
    remote = _write(
        tmp_path,
        "remote.json",
        _record(
            intermediate_max_absolute_errors={
                **STAGES,
                "situ_max_abs": -1.0,
            }
        ),
    )
    try:
        compare(local, remote)
    except ValueError as exc:
        assert "exceeds" in str(exc)
    else:
        raise AssertionError("negative error was not rejected")


if __name__ == "__main__":
    raise SystemExit(0)
