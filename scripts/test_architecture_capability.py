#!/usr/bin/env python3
"""Validate P1-04 architecture capability example manifests."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/history/evidence"
SCHEMA_PATH = ROOT / "docs/formats/architecture-capability-v1.schema.json"

EXAMPLES = {
    "qwen4": "2026-12-20-p1-04-architecture-capability-qwen4.json",
    "lfm25": "2026-12-20-p1-04-architecture-capability-lfm25.json",
    "inkling": "2026-12-20-p1-04-architecture-capability-inkling.json",
    "ternary": "2026-12-20-p1-04-architecture-capability-ternary.json",
}


def load_schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text())  # type: ignore[no-any-return]


def load_example(name: str) -> dict:
    return json.loads((EVIDENCE / EXAMPLES[name]).read_text())  # type: ignore[no-any-return]


class ArchitectureCapabilityTests(unittest.TestCase):
    def test_schema_is_valid_draft202012(self) -> None:
        try:
            import jsonschema
        except ImportError:
            self.skipTest("optional jsonschema package is unavailable")
        jsonschema.Draft202012Validator.check_schema(load_schema())

    def test_examples_validate_against_schema(self) -> None:
        try:
            import jsonschema
        except ImportError:
            self.skipTest("optional jsonschema package is unavailable")
        validator = jsonschema.Draft202012Validator(
            load_schema(), format_checker=jsonschema.FormatChecker()
        )
        for name in EXAMPLES:
            with self.subTest(example=name):
                validator.validate(load_example(name))

    def test_examples_cite_evidence(self) -> None:
        for name in EXAMPLES:
            with self.subTest(example=name):
                doc = load_example(name)
                self.assertGreaterEqual(len(doc["evidence"]), 1)
                for ref in doc["evidence"]:
                    self.assertTrue((ROOT / ref).exists(), f"missing evidence: {ref}")

    def test_dense_model_has_no_moe_or_loop(self) -> None:
        doc = load_example("ternary")
        self.assertIsNone(doc["moe"])
        self.assertIsNone(doc["loop"])
        self.assertIsNone(doc["lookup_table"])

    def test_looped_model_declares_loop_and_per_pass_state(self) -> None:
        doc = load_example("inkling")
        self.assertIsNotNone(doc["loop"])
        self.assertTrue(doc["state"]["per_pass"])
        self.assertEqual(doc["state"]["slots"], 48)

    def test_qwen4_declares_ngram_table_and_hybrid_attention(self) -> None:
        doc = load_example("qwen4")
        self.assertIsNotNone(doc["lookup_table"])
        self.assertEqual(doc["lookup_table"]["role"], "ngram")
        self.assertIn("gated_deltanet", doc["attention"]["kinds"])
        self.assertIn("qsa", doc["attention"]["kinds"])

    def test_invalid_format_rejected(self) -> None:
        try:
            import jsonschema
        except ImportError:
            self.skipTest("optional jsonschema package is unavailable")
        validator = jsonschema.Draft202012Validator(load_schema())
        doc = load_example("qwen4")
        doc["format"] = "llm-asm-wrong"
        with self.assertRaises(jsonschema.ValidationError):
            validator.validate(doc)

    def test_missing_required_field_rejected(self) -> None:
        try:
            import jsonschema
        except ImportError:
            self.skipTest("optional jsonschema package is unavailable")
        validator = jsonschema.Draft202012Validator(load_schema())
        doc = load_example("qwen4")
        del doc["kernels_required"]
        with self.assertRaises(jsonschema.ValidationError):
            validator.validate(doc)


if __name__ == "__main__":
    unittest.main()
