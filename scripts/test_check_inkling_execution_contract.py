#!/usr/bin/env python3
"""Tests for check_inkling_execution_contract structure and validate function."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import check_inkling_execution_contract
import pytest

ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = ROOT / "docs/history/evidence/2026-12-04-p1-39-full-tensor-contract.json"
SUMMARY_PATH = ROOT / "docs/history/evidence/2026-12-04-p1-24-inkling-full-inventory-summary.json"
FULL_PATH = ROOT / "docs/history/evidence/2026-12-04-t5500-inkling-iq3s-runtime-tensors.json"


def _load():
    contract = json.loads(CONTRACT_PATH.read_text())
    summary = json.loads(SUMMARY_PATH.read_text())
    full = json.loads(FULL_PATH.read_text())
    return contract, summary, full


def test_module_imports() -> None:
    """check_inkling_execution_contract module can be imported."""
    assert hasattr(check_inkling_execution_contract, "validate")
    assert hasattr(check_inkling_execution_contract, "main")


def test_validate_accepts_pinned_full_contract() -> None:
    """validate returns the pinned result for the committed full contract."""
    contract, summary, full = _load()
    result = check_inkling_execution_contract.validate(contract, summary, full)
    assert result["layer_families"] == 40
    assert result["layer_tensors"] == 699
    assert result["global_tensors_mapped"] == 5
    assert result["tensor_records"] == 704
    assert result["runtime_executable"] is False


def test_validate_rejects_executable_contract() -> None:
    """validate raises when runtime_executable is not False."""
    contract, summary, full = _load()
    contract["runtime_executable"] = True
    with pytest.raises(ValueError, match="non-executable"):
        check_inkling_execution_contract.validate(contract, summary, full)


def test_validate_rejects_duplicate_family() -> None:
    """validate raises when a family contract is duplicated."""
    contract, summary, full = _load()
    contract["layer_families"].append(copy.deepcopy(contract["layer_families"][0]))
    with pytest.raises(ValueError, match="duplicate family"):
        check_inkling_execution_contract.validate(contract, summary, full)


def test_validate_rejects_family_coverage_mismatch() -> None:
    """validate raises when family coverage does not match the inventory."""
    contract, summary, full = _load()
    contract["layer_families"] = contract["layer_families"][:-1]
    with pytest.raises(ValueError, match="family coverage mismatch"):
        check_inkling_execution_contract.validate(contract, summary, full)


def test_validate_rejects_tensor_count_mismatch() -> None:
    """validate raises when a family tensor count differs from the inventory."""
    contract, summary, full = _load()
    contract["layer_families"][0]["tensor_count"] += 1
    with pytest.raises(ValueError, match="tensor count mismatch"):
        check_inkling_execution_contract.validate(contract, summary, full)


def test_validate_rejects_missing_graph_role() -> None:
    """validate raises when a family lacks a graph role or source location."""
    contract, summary, full = _load()
    contract["layer_families"][0]["graph_role"] = ""
    with pytest.raises(ValueError, match="missing graph role/source"):
        check_inkling_execution_contract.validate(contract, summary, full)


def test_validate_rejects_runtime_supported_family() -> None:
    """validate raises when a family claims runtime support."""
    contract, summary, full = _load()
    contract["layer_families"][0]["runtime_supported"] = True
    with pytest.raises(ValueError, match="runtime support must remain false"):
        check_inkling_execution_contract.validate(contract, summary, full)


def test_validate_rejects_layer_coverage_mismatch() -> None:
    """validate raises when a family layer list does not match its count."""
    contract, summary, full = _load()
    contract["layer_families"][0]["layers"] = contract["layer_families"][0]["layers"][:-1]
    with pytest.raises(ValueError, match="layer coverage mismatch"):
        check_inkling_execution_contract.validate(contract, summary, full)


def test_validate_rejects_global_metadata_mismatch() -> None:
    """validate raises when a global tensor record differs from the inventory."""
    contract, summary, full = _load()
    contract["global_tensors"][0]["byte_size"] += 1
    with pytest.raises(ValueError, match="global tensor metadata mismatch"):
        check_inkling_execution_contract.validate(contract, summary, full)


def test_validate_rejects_global_name_coverage_mismatch() -> None:
    """validate raises when global tensor names do not match the inventory."""
    contract, summary, full = _load()
    contract["global_tensors"][0]["name"] = "wrong.name"
    with pytest.raises(ValueError, match="global tensor name coverage mismatch"):
        check_inkling_execution_contract.validate(contract, summary, full)


def test_validate_rejects_unmapped_global_records() -> None:
    """validate raises when global tensor records remain unmapped."""
    contract, summary, full = _load()
    contract["unmapped_global_tensor_count"] = 1
    with pytest.raises(ValueError, match="remain unmapped"):
        check_inkling_execution_contract.validate(contract, summary, full)


def test_validate_rejects_global_runtime_supported() -> None:
    """validate raises when a global tensor claims runtime support."""
    contract, summary, full = _load()
    contract["global_tensors"][0]["runtime_supported"] = True
    with pytest.raises(ValueError, match="runtime support must remain false"):
        check_inkling_execution_contract.validate(contract, summary, full)


def test_validate_rejects_global_missing_loader_role() -> None:
    """validate raises when a global tensor lacks a loader role or source."""
    contract, summary, full = _load()
    contract["global_tensors"][0]["loader_role"] = ""
    with pytest.raises(ValueError, match="missing loader role/source"):
        check_inkling_execution_contract.validate(contract, summary, full)


def test_validate_rejects_layer_metadata_mismatch() -> None:
    """validate raises when a layer tensor record differs from the inventory."""
    contract, summary, full = _load()
    contract["layer_families"][0]["records"][0]["byte_size"] += 1
    with pytest.raises(ValueError, match="layer tensor metadata mismatch"):
        check_inkling_execution_contract.validate(contract, summary, full)


def test_validate_rejects_record_count_mismatch() -> None:
    """validate raises when the complete record count is wrong."""
    contract, summary, full = _load()
    contract["record_count"] += 1
    with pytest.raises(ValueError, match="record count mismatch"):
        check_inkling_execution_contract.validate(contract, summary, full)


def test_validate_rejects_incomplete_tensor_records() -> None:
    """validate raises when a family omits one of its tensor records."""
    contract, summary, full = _load()
    contract["layer_families"][0]["records"] = contract["layer_families"][0]["records"][:-1]
    with pytest.raises(ValueError, match="incomplete tensor records"):
        check_inkling_execution_contract.validate(contract, summary, full)


def test_validate_rejects_wrong_inventory_artifact() -> None:
    """validate raises when a complete contract names a different inventory file."""
    contract, summary, full = _load()
    contract["inventory_source_file"] = "other.json"
    with pytest.raises(ValueError, match="different inventory artifact"):
        check_inkling_execution_contract.validate(contract, summary, full)


def test_validate_rejects_global_count_mismatch() -> None:
    """validate raises when the summary global count disagrees with the inventory."""
    contract, summary, full = _load()
    summary["global_tensor_count"] = 99
    with pytest.raises(ValueError, match="global tensor inventory count mismatch"):
        check_inkling_execution_contract.validate(contract, summary, full)
