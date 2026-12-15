#!/usr/bin/env python3
"""Validate P4.2 model fingerprint manifests and invalidation boundaries."""

from __future__ import annotations

import copy
import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/history/evidence"
SCHEMA_PATH = ROOT / "docs/formats/model-fingerprint-v1.schema.json"


def canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def calculate_fingerprints(document: dict) -> dict[str, str]:
    model_sha256 = hashlib.sha256(canonical_json(document["model"])).hexdigest()
    runtime_contract_sha256 = hashlib.sha256(
        canonical_json(
            {"model_sha256": model_sha256, "runtime_contract": document["runtime_contract"]}
        )
    ).hexdigest()
    return {"model_sha256": model_sha256, "runtime_contract_sha256": runtime_contract_sha256}


def load_example(name: str) -> dict:
    return json.loads((EVIDENCE / f"2026-12-08-p4-2-model-fingerprint-{name}.json").read_text())  # type: ignore[no-any-return]


class ModelFingerprintTests(unittest.TestCase):
    def test_golden_examples_validate_against_schema(self) -> None:
        try:
            import jsonschema
        except ImportError:
            self.skipTest("optional jsonschema package is unavailable")
        schema = json.loads(SCHEMA_PATH.read_text())
        jsonschema.Draft202012Validator.check_schema(schema)
        validator = jsonschema.Draft202012Validator(
            schema, format_checker=jsonschema.FormatChecker()
        )
        for name in ("qwen4", "inkling"):
            with self.subTest(name=name):
                validator.validate(load_example(name))

    def test_golden_digests_match_canonical_projection(self) -> None:
        for name in ("qwen4", "inkling"):
            with self.subTest(name=name):
                document = load_example(name)
                self.assertEqual(document["fingerprints"], calculate_fingerprints(document))

    def test_runtime_contract_change_preserves_model_identity(self) -> None:
        document = load_example("qwen4")
        changed = copy.deepcopy(document)
        changed["runtime_contract"]["context_tokens"] = 1024
        baseline = calculate_fingerprints(document)
        updated = calculate_fingerprints(changed)
        self.assertEqual(baseline["model_sha256"], updated["model_sha256"])
        self.assertNotEqual(baseline["runtime_contract_sha256"], updated["runtime_contract_sha256"])

    def test_adapter_or_table_change_invalidates_model_and_runtime(self) -> None:
        document = load_example("qwen4")
        document["model"]["lookup_table"] = {
            "sha256": "a" * 64,
            "layout": "rows-v1",
            "entry_count": 4,
        }
        changed = copy.deepcopy(document)
        changed["model"]["adapter"]["scale"] = 0.75
        baseline = calculate_fingerprints(document)
        updated = calculate_fingerprints(changed)
        self.assertNotEqual(baseline["model_sha256"], updated["model_sha256"])
        self.assertNotEqual(baseline["runtime_contract_sha256"], updated["runtime_contract_sha256"])

    def test_content_hash_and_quantization_invalidate_model_identity(self) -> None:
        document = load_example("inkling")
        changed = copy.deepcopy(document)
        changed["model"]["weights"][0]["quantization"] = "IQ4_NL"
        baseline = calculate_fingerprints(document)
        updated = calculate_fingerprints(changed)
        self.assertNotEqual(baseline["model_sha256"], updated["model_sha256"])

    def test_examples_reference_existing_source_evidence(self) -> None:
        for name in ("qwen4", "inkling"):
            for evidence in load_example(name)["source_evidence"]:
                with self.subTest(name=name, evidence=evidence):
                    self.assertTrue((EVIDENCE / evidence).is_file())


if __name__ == "__main__":
    unittest.main()
