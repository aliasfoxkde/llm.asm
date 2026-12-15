#!/usr/bin/env python3
"""Tests for the expert down-projection evidence audit."""

from __future__ import annotations

import unittest
from typing import Any

from audit_inkling_down_projection_coverage import MODEL_SHA256, SOURCE_REVISION, audit


class DownProjectionCoverageAuditTest(unittest.TestCase):
    activation: dict[str, Any]
    inventory: dict[str, Any]
    projection: dict[str, Any]

    def setUp(self) -> None:
        self.inventory = {
            "file": "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
            "file_size": 11_425_259_648,
            "tensors": [
                {
                    "name": "blk.11.ffn_down_exps.weight",
                    "type_name": "IQ4_NL",
                    "shape": [1152, 2304, 128],
                },
                {
                    "name": "blk.11.ffn_gate_up_exps.weight",
                    "type_name": "IQ3_XXS",
                    "shape": [2304, 2304, 128],
                },
            ],
        }
        self.projection = {
            "model_sha256": MODEL_SHA256,
            "pinned_llama_cpp_revision": SOURCE_REVISION,
            "records": [
                {
                    "tensor": "blk.11.ffn_down_exps.weight",
                    "active_routes": 64,
                    "inactive_routes": 0,
                    "assembly_c_max_abs_error": 0.0,
                }
            ],
            "active_routes": 2880,
            "iq4_nl_nodes": 1,
            "upstream_max_absolute_error": 0.0008,
        }
        self.activation = {
            "model_sha256": MODEL_SHA256,
            "source_revision": SOURCE_REVISION,
            "visits": [{"state_slot": slot, "activation_values": 73728} for slot in (11, 29, 41)],
        }

    def test_accepts_complete_pinned_route_coverage(self) -> None:
        result = audit(self.inventory, self.projection, self.activation)
        self.assertEqual(result["iq4_nl_expert_down_tensors"], 1)
        self.assertTrue(result["arithmetic_coverage_complete"])
        self.assertTrue(result["cross_capture_bridge_pending"])

    def test_rejects_missing_tensor_coverage(self) -> None:
        self.projection["records"] = []
        with self.assertRaisesRegex(ValueError, "tensor set"):
            audit(self.inventory, self.projection, self.activation)

    def test_rejects_incomplete_active_route_count(self) -> None:
        self.projection["records"][0]["active_routes"] = 63
        with self.assertRaisesRegex(ValueError, "route or assembly/C"):
            audit(self.inventory, self.projection, self.activation)

    def test_rejects_model_hash_mismatch(self) -> None:
        self.activation["model_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "model hash"):
            audit(self.inventory, self.projection, self.activation)


if __name__ == "__main__":
    unittest.main()
