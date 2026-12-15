#!/usr/bin/env python3
"""Negative mutation tests for the full Inkling metadata contract."""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path
from typing import Any

from check_inkling_full_inventory import validate_full_inventory

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/history/evidence"


class InklingFullInventoryTest(unittest.TestCase):
    golden: Any
    manifest: Any

    @classmethod
    def setUpClass(cls) -> None:
        cls.golden = json.loads(
            (EVIDENCE / "2026-12-04-t5500-inkling-iq3s-runtime-tensors.json").read_text()
        )
        cls.manifest = json.loads((EVIDENCE / "2026-12-04-inkling-model-manifest.json").read_text())

    def actual(self) -> dict:
        return copy.deepcopy(self.golden)

    def test_pinned_full_inventory_passes(self) -> None:
        result = validate_full_inventory(self.actual(), self.golden, self.manifest)
        self.assertEqual(result["tensor_count"], 704)
        self.assertEqual(result["global_tensor_count"], 5)
        self.assertEqual(result["family_layer_coverage"]["blk.*.loop_msg_query.weight"], 12)

    def test_missing_and_extra_tensor_reject(self) -> None:
        actual = self.actual()
        actual["tensors"].pop()
        with self.assertRaisesRegex(ValueError, "name inventory mismatch"):
            validate_full_inventory(actual, self.golden, self.manifest)
        actual = self.actual()
        extra = copy.deepcopy(actual["tensors"][0])
        extra["name"] = "blk.99.attn_q.weight"
        actual["tensors"].append(extra)
        with self.assertRaisesRegex(ValueError, "name inventory mismatch"):
            validate_full_inventory(actual, self.golden, self.manifest)

    def test_shape_type_and_offset_mutations_reject(self) -> None:
        for field, value in (("shape", [1]), ("type_id", 0), ("offset", 0)):
            with self.subTest(field=field):
                actual = self.actual()
                actual["tensors"][0][field] = value
                with self.assertRaisesRegex(ValueError, "tensor metadata mismatch"):
                    validate_full_inventory(actual, self.golden, self.manifest)

    def test_loop_metadata_and_architecture_mutations_reject(self) -> None:
        actual = self.actual()
        actual["metadata"]["inkling2_loop.loop.count"] = 4
        with self.assertRaisesRegex(ValueError, "metadata mismatch"):
            validate_full_inventory(actual, self.golden, self.manifest)
        actual = self.actual()
        actual["architecture"] = "qwen3"
        with self.assertRaisesRegex(ValueError, "metadata mismatch"):
            validate_full_inventory(actual, self.golden, self.manifest)


if __name__ == "__main__":
    unittest.main()
