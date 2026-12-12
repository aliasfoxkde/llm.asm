#!/usr/bin/env python3
"""Tests fail-closed per-tensor Inkling source-role mapping."""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from inkling_tensor_role_map import build_role_map, validate_role_map

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = json.loads(
    (ROOT / "docs/history/evidence/2026-12-04-t5500-inkling-iq3s-runtime-tensors.json").read_text()
)
CONTRACT = json.loads(
    (ROOT / "docs/history/evidence/2026-12-04-p1-39-full-tensor-contract.json").read_text()
)


class InklingTensorRoleMapTests(unittest.TestCase):
    def make_map(self, inventory=None, contract=None):
        return build_role_map(
            inventory or copy.deepcopy(INVENTORY),
            contract or copy.deepcopy(CONTRACT),
            "fixture.json",
            "0" * 64,
        )

    def test_maps_all_layer_and_global_tensor_roles_without_enabling_runtime(self):
        result = self.make_map()
        self.assertEqual(
            (
                result["source_tensor_count"],
                result["layer_tensor_count"],
                result["global_tensor_count"],
            ),
            (704, 699, 5),
        )
        self.assertFalse(result["runtime_executable"])
        self.assertTrue(all(item["runtime_supported"] is False for item in result["mappings"]))

    def test_rejects_tensor_inventory_drift(self):
        inventory = copy.deepcopy(INVENTORY)
        inventory["tensors"].pop()
        with self.assertRaisesRegex(ValueError, "704 unique"):
            self.make_map(inventory=inventory)

    def test_rejects_layer_record_shape_mismatch(self):
        inventory = copy.deepcopy(INVENTORY)
        item = next(t for t in inventory["tensors"] if t["name"].startswith("blk."))
        item["shape"][0] += 1
        with self.assertRaisesRegex(ValueError, "layer source contract mismatch"):
            self.make_map(inventory=inventory)

    def test_rejects_runtime_enabled_or_missing_global_role(self):
        contract = copy.deepcopy(CONTRACT)
        contract["global_tensors"][0]["runtime_supported"] = True
        with self.assertRaisesRegex(ValueError, "runtime-enabled global"):
            self.make_map(contract=contract)
        contract = copy.deepcopy(CONTRACT)
        contract["global_tensors"][0]["loader_role"] = ""
        with self.assertRaisesRegex(ValueError, "incomplete global loader mapping"):
            self.make_map(contract=contract)

    def test_validator_rejects_modified_source_role(self):
        result = self.make_map()
        result["mappings"][0]["source_role"] = "unsupported"
        with self.assertRaisesRegex(ValueError, "source-role mismatch"):
            validate_role_map(result, INVENTORY, CONTRACT)


if __name__ == "__main__":
    unittest.main()
