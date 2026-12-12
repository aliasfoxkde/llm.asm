#!/usr/bin/env python3
"""Deterministic tests for the non-executable Inkling metadata schema proposal."""

from __future__ import annotations

import copy
import unittest

from inkling_runtime_schema import build_proposal, validate_proposal


def fixture() -> tuple[dict, dict]:
    inventory = {
        "file": "inkling.gguf",
        "file_size": 4096,
        "tensor_count": 2,
        "architecture": "inkling2_loop",
        "metadata": {
            "inkling2_loop.block_count": 4,
            "inkling2_loop.embedding_length": 8,
            "inkling2_loop.loop.start": 1,
            "inkling2_loop.loop.end": 3,
            "inkling2_loop.loop.count": 2,
            "inkling2_loop.loop.gate_rank": 64,
            "inkling2_loop.loop.varying": False,
        },
        "tensors": [{"name": "a"}, {"name": "b"}],
    }
    manifest = {
        "base_model": {
            "revision": "abc",
            "architecture": "inkling2_loop",
            "config": {
                "layers": 4,
                "hidden_size": 8,
                "loop_start_layer": 1,
                "loop_end_layer": 3,
                "loop_passes": 2,
            },
        },
        "gguf_candidates": [{"file": "inkling.gguf", "bytes": 4096, "sha256": "def"}],
    }
    return inventory, manifest


class InklingRuntimeSchemaTest(unittest.TestCase):
    def test_fixed_loop_produces_unique_state_slots_and_shared_weights(self) -> None:
        inv, manifest = fixture()
        proposal = build_proposal(inv, manifest, "inventory.json")
        validate_proposal(proposal)
        self.assertEqual(len(proposal["visits"]), 6)
        core = [v for v in proposal["visits"] if v["physical_layer"] in (1, 2)]
        self.assertEqual(len(core), 4)
        self.assertEqual({v["weight_key"] for v in core}, {"blk.1", "blk.2"})
        self.assertEqual(len({v["state_slot"] for v in core}), 4)
        self.assertFalse(proposal["runtime_executable"])

    def test_wrong_source_architecture_rejects(self) -> None:
        inv, manifest = fixture()
        inv["architecture"] = "qwen3"
        with self.assertRaisesRegex(ValueError, "unsupported architecture"):
            build_proposal(inv, manifest, "inventory.json")

    def test_bad_state_alias_rejects(self) -> None:
        inv, manifest = fixture()
        proposal = build_proposal(inv, manifest, "inventory.json")
        proposal["visits"][2]["state_slot"] = proposal["visits"][1]["state_slot"]
        with self.assertRaisesRegex(ValueError, "execution visits"):
            validate_proposal(proposal)

    def test_runtime_ready_or_unlisted_features_reject(self) -> None:
        inv, manifest = fixture()
        proposal = build_proposal(inv, manifest, "inventory.json")
        executable = copy.deepcopy(proposal)
        executable["runtime_executable"] = True
        with self.assertRaisesRegex(ValueError, "non-executable"):
            validate_proposal(executable)
        proposal["unimplemented_features"].pop()
        with self.assertRaisesRegex(ValueError, "must be explicit"):
            validate_proposal(proposal)

    def test_unpinned_inventory_rejects(self) -> None:
        inv, manifest = fixture()
        inv["file_size"] += 1
        with self.assertRaisesRegex(ValueError, "pinned GGUF"):
            build_proposal(inv, manifest, "inventory.json")


if __name__ == "__main__":
    unittest.main()
