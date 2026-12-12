#!/usr/bin/env python3
"""Deterministic contract tests for Inkling loop tensor mapping."""

from __future__ import annotations

import copy
import unittest

from check_inkling_loop_tensors import validate_inventory


def fixture() -> tuple[dict, dict]:
    hidden, rank = 2, 1
    tensors = []
    for layer in (1, 2):
        prefix = f"blk.{layer}.loop_"
        tensors.append({"name": prefix + "msg_query.weight", "shape": [hidden, 4], "type_id": 0})
        for controller in ("q", "k", "v", "ffn"):
            tensors.extend(
                [
                    {
                        "name": prefix + f"{controller}_ctrl_down.weight",
                        "shape": [2 * hidden, rank],
                        "type_id": 0,
                    },
                    {
                        "name": prefix + f"{controller}_ctrl_gain.weight",
                        "shape": [rank, hidden],
                        "type_id": 0,
                    },
                    {
                        "name": prefix + f"{controller}_ctrl_forget.weight",
                        "shape": [rank, hidden],
                        "type_id": 0,
                    },
                ]
            )
    inventory = {
        "file": "tiny.gguf",
        "file_size": 100,
        "architecture": "inkling2_loop",
        "metadata": {
            "general.architecture": "inkling2_loop",
            "inkling2_loop.block_count": 4,
            "inkling2_loop.embedding_length": hidden,
            "inkling2_loop.loop.start": 1,
            "inkling2_loop.loop.end": 3,
            "inkling2_loop.loop.count": 2,
            "inkling2_loop.loop.gate_rank": rank,
            "inkling2_loop.loop.varying": False,
        },
        "tensors": tensors,
    }
    manifest = {
        "gguf_candidates": [{"file": "tiny.gguf", "bytes": 100}],
        "base_model": {
            "config": {
                "layers": 4,
                "hidden_size": hidden,
                "loop_start_layer": 1,
                "loop_end_layer": 3,
                "loop_passes": 2,
            }
        },
    }
    return inventory, manifest


class InklingLoopTensorContractTest(unittest.TestCase):
    def test_valid_contract_matches_all_controller_tensors(self) -> None:
        inventory, manifest = fixture()
        result = validate_inventory(inventory, manifest)
        self.assertEqual(result["tensor_count"], 26)
        self.assertEqual(result["core_layers"], 2)

    def test_missing_tensor_rejects(self) -> None:
        inventory, manifest = fixture()
        inventory["tensors"].pop()
        with self.assertRaisesRegex(ValueError, "missing=1"):
            validate_inventory(inventory, manifest)

    def test_wrong_shape_or_type_rejects(self) -> None:
        inventory, manifest = fixture()
        inventory["tensors"][0]["type_id"] = 30
        with self.assertRaisesRegex(ValueError, "descriptor mismatch"):
            validate_inventory(inventory, manifest)

    def test_extra_or_unsupported_loop_tensor_rejects(self) -> None:
        inventory, manifest = fixture()
        extra = copy.deepcopy(inventory["tensors"][0])
        extra["name"] = "blk.0.loop_msg_query.weight"
        inventory["tensors"].append(extra)
        with self.assertRaisesRegex(ValueError, "extra=1"):
            validate_inventory(inventory, manifest)


if __name__ == "__main__":
    unittest.main()
