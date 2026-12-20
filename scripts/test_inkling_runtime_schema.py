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

    def test_non_inkling_manifest_architecture_rejects(self) -> None:
        """build_proposal rejects a model manifest whose architecture is not Inkling2Loop."""
        inv, manifest = fixture()
        manifest["base_model"]["architecture"] = "qwen3"
        with self.assertRaisesRegex(ValueError, "not Inkling2Loop"):
            build_proposal(inv, manifest, "inventory.json")

    def test_candidate_byte_mismatch_rejects(self) -> None:
        """build_proposal rejects when the pinned candidate byte size differs."""
        inv, manifest = fixture()
        manifest["gguf_candidates"][0]["bytes"] += 1
        with self.assertRaisesRegex(ValueError, "pinned GGUF candidate"):
            build_proposal(inv, manifest, "inventory.json")

    def test_gguf_metadata_mismatch_rejects(self) -> None:
        """build_proposal rejects when GGUF metadata disagrees with the manifest config."""
        inv, manifest = fixture()
        inv["metadata"]["inkling2_loop.block_count"] = 5
        with self.assertRaisesRegex(ValueError, "GGUF metadata mismatch"):
            build_proposal(inv, manifest, "inventory.json")

    def test_varying_loop_metadata_rejects(self) -> None:
        """build_proposal rejects loop metadata that is not fixed-count."""
        inv, manifest = fixture()
        inv["metadata"]["inkling2_loop.loop.varying"] = True
        with self.assertRaisesRegex(ValueError, "fixed-count loop"):
            build_proposal(inv, manifest, "inventory.json")

    def test_tensor_count_mismatch_rejects(self) -> None:
        """build_proposal rejects when the tensor list length differs from tensor_count."""
        inv, manifest = fixture()
        inv["tensor_count"] = 3
        with self.assertRaisesRegex(ValueError, "inventory count or names"):
            build_proposal(inv, manifest, "inventory.json")

    def test_duplicate_tensor_names_reject(self) -> None:
        """build_proposal rejects duplicate tensor names."""
        inv, manifest = fixture()
        inv["tensors"] = [{"name": "a"}, {"name": "a"}]
        with self.assertRaisesRegex(ValueError, "inventory count or names"):
            build_proposal(inv, manifest, "inventory.json")

    def test_unsupported_schema_rejects(self) -> None:
        """validate_proposal rejects an unsupported schema identifier."""
        inv, manifest = fixture()
        proposal = build_proposal(inv, manifest, "inventory.json")
        proposal["schema"] = "wrong"
        with self.assertRaisesRegex(ValueError, "unsupported proposal schema"):
            validate_proposal(proposal)

    def test_unsupported_schema_version_rejects(self) -> None:
        """validate_proposal rejects an unsupported schema version."""
        inv, manifest = fixture()
        proposal = build_proposal(inv, manifest, "inventory.json")
        proposal["schema_version"] = 2
        with self.assertRaisesRegex(ValueError, "unsupported proposal schema"):
            validate_proposal(proposal)

    def test_visit_mismatch_rejects(self) -> None:
        """validate_proposal rejects visits that differ from the derived expectation."""
        inv, manifest = fixture()
        proposal = build_proposal(inv, manifest, "inventory.json")
        proposal["visits"][0]["physical_layer"] = 99
        with self.assertRaisesRegex(ValueError, "execution visits"):
            validate_proposal(proposal)


if __name__ == "__main__":
    unittest.main()
