#!/usr/bin/env python3
"""Tests pinned Inkling GGUF metadata validation and fail-closed behavior."""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from check_inkling_model_metadata import validate

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = json.loads(
    (ROOT / "docs/history/evidence/2026-12-04-t5500-inkling-iq3s-runtime-tensors.json").read_text()
)
MANIFEST = json.loads(
    (ROOT / "docs/history/evidence/2026-12-04-inkling-model-manifest.json").read_text()
)


class InklingModelMetadataTests(unittest.TestCase):
    def check(self, inventory=None, manifest=None):
        return validate(
            copy.deepcopy(inventory or INVENTORY),
            copy.deepcopy(manifest or MANIFEST),
            "fixture.json",
            "0" * 64,
        )

    def test_pinned_metadata_matches_manifest_and_remains_non_executable(self):
        result = self.check()
        self.assertGreaterEqual(len(result["validated_metadata_keys"]), 20)
        self.assertEqual(result["validated_tensor_count"], 704)
        self.assertFalse(result["runtime_executable"])

    def test_rejects_architecture_inventory_and_candidate_drift(self):
        inventory = copy.deepcopy(INVENTORY)
        inventory["architecture"] = "qwen3"
        with self.assertRaisesRegex(ValueError, "architecture"):
            self.check(inventory=inventory)
        inventory = copy.deepcopy(INVENTORY)
        inventory["tensor_count"] = 703
        with self.assertRaisesRegex(ValueError, "704 records"):
            self.check(inventory=inventory)
        inventory = copy.deepcopy(INVENTORY)
        inventory["file_size"] += 1
        with self.assertRaisesRegex(ValueError, "size"):
            self.check(inventory=inventory)

    def test_rejects_loop_attention_moe_and_vocabulary_mutations(self):
        for key, value in (
            ("inkling2_loop.loop.count", 4),
            ("inkling2_loop.attention.sliding_window_pattern", [False] * 24),
            ("inkling2_loop.expert_used_count", 16),
            ("inkling2_loop.vocab_size_unpadded", 200057),
        ):
            inventory = copy.deepcopy(INVENTORY)
            inventory["metadata"][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                self.check(inventory=inventory)

    def test_rejects_missing_header_metadata_and_unpinned_tokenizer(self):
        inventory = copy.deepcopy(INVENTORY)
        del inventory["metadata"]["inkling2_loop.loop.gate_rank"]
        with self.assertRaisesRegex(ValueError, "missing"):
            self.check(inventory=inventory)
        manifest = copy.deepcopy(MANIFEST)
        manifest["base_model"]["tokenizer"].pop("sha256")
        with self.assertRaisesRegex(ValueError, "tokenizer identity"):
            self.check(manifest=manifest)

    def test_rejects_non_inkling_model_manifest(self):
        manifest = copy.deepcopy(MANIFEST)
        manifest["base_model"]["architecture"] = "qwen3"
        with self.assertRaisesRegex(ValueError, "model manifest architecture"):
            self.check(manifest=manifest)


if __name__ == "__main__":
    unittest.main()
