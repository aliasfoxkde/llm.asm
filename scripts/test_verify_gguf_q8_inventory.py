#!/usr/bin/env python3
"""Tests for bundled Q8_0 inventory oracle verification."""

from __future__ import annotations

import unittest
from typing import Any

from verify_gguf_q8_inventory import verify_inventory


class Q8InventoryVerifierTest(unittest.TestCase):
    inventory: dict[str, Any]
    payload: Any

    def setUp(self) -> None:
        self.inventory = {
            "architecture": "inkling2_loop",
            "tensors": [
                {
                    "name": "blk.6.attn_v.weight",
                    "shape": [1, 32],
                    "type_id": 8,
                    "offset": 128,
                    "byte_size": 34,
                }
            ],
        }
        self.payload = bytes.fromhex("003c") + bytes(range(32))

    def test_single_tensor_matches_compiled_c_oracle(self) -> None:
        result = verify_inventory(self.inventory, self.payload)
        self.assertEqual(result["q8_tensor_count"], 1)
        self.assertTrue(result["all_python_c_equal"])

    def test_truncated_or_trailing_bundle_rejects(self) -> None:
        with self.assertRaisesRegex(ValueError, "truncated payload"):
            verify_inventory(self.inventory, self.payload[:-1])
        with self.assertRaisesRegex(ValueError, "unreferenced trailing"):
            verify_inventory(self.inventory, self.payload + b"x")


if __name__ == "__main__":
    unittest.main()
