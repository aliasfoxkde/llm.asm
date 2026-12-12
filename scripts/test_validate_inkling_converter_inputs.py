#!/usr/bin/env python3
"""Deterministic fail-closed tests for the offline Inkling converter preflight."""

import hashlib
import json
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from validate_inkling_converter_inputs import build_preflight


ROOT = pathlib.Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/history/evidence"


def inputs():
    paths = {
        "model_manifest": EVIDENCE / "2026-12-04-inkling-model-manifest.json",
        "inventory": EVIDENCE / "2026-12-04-t5500-inkling-iq3s-runtime-tensors.json",
        "role_map": EVIDENCE / "2026-12-05-p1-122-inkling-tensor-role-map.json",
        "metadata": EVIDENCE / "2026-12-05-p1-123-model-metadata-validation.json",
        "input_contract": EVIDENCE / "2026-12-05-p1-128-inkling-model-input-contract.json",
        "template_render": EVIDENCE / "2026-12-05-p1-129-chat-template-render.json",
        "stop_tokens": EVIDENCE / "2026-12-05-p1-130-stop-token-validation.json",
    }
    raw_inventory = paths["inventory"].read_bytes()
    return (
        json.loads(paths["model_manifest"].read_text()),
        json.loads(raw_inventory),
        hashlib.sha256(raw_inventory).hexdigest(),
        json.loads(paths["role_map"].read_text()),
        json.loads(paths["metadata"].read_text()),
        json.loads(paths["input_contract"].read_text()),
        json.loads(paths["template_render"].read_text()),
        json.loads(paths["stop_tokens"].read_text()),
    )


def validate(args):
    return build_preflight(*args)


class InklingConverterInputPreflightTest(unittest.TestCase):
    def test_preflight_passes_but_conversion_stays_disabled(self):
        result = validate(inputs())
        self.assertTrue(result["preflight_passed"])
        self.assertFalse(result["conversion_allowed"])
        self.assertFalse(result["runtime_executable"])
        self.assertEqual(result["tensor_count"], 704)
        self.assertEqual(
            result["metadata_variants_checked"],
            ["Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf", "Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf"],
        )

    def test_rejects_inventory_role_map_drift(self):
        args = list(inputs())
        args[3]["mappings"].pop()
        with self.assertRaisesRegex(ValueError, "coverage differ"):
            validate(args)

    def test_rejects_any_runtime_enabled_tensor_role(self):
        args = list(inputs())
        args[3]["mappings"][0]["runtime_supported"] = True
        with self.assertRaisesRegex(ValueError, "runtime-enabled role"):
            validate(args)

    def test_rejects_drifted_render_or_tokenizer_contract(self):
        args = list(inputs())
        args[6]["chat_template_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "rendered-template evidence"):
            validate(args)
        args = list(inputs())
        args[5]["unimplemented_features"].pop()
        with self.assertRaisesRegex(ValueError, "model input contract"):
            validate(args)

    def test_rejects_wrong_stop_token_mapping_or_missing_variant(self):
        args = list(inputs())
        args[7]["artifacts"][1]["eos"]["id"] = 7
        with self.assertRaisesRegex(ValueError, "stop-token evidence"):
            validate(args)
        args = list(inputs())
        args[7]["artifacts"].pop()
        with self.assertRaisesRegex(ValueError, "both pinned artifact stop-token"):
            validate(args)


if __name__ == "__main__":
    unittest.main()
