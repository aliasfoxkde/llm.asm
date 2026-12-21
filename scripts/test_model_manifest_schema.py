#!/usr/bin/env python3
"""Validate P1-01/P1-02/P1-03 model manifest schema and fixtures."""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

import jsonschema
from gguf_raw_metadata_inventory import GGML_TYPES

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "docs/formats/fixtures"
SCHEMA_PATH = ROOT / "docs/formats/model-manifest-v1.schema.json"

# name -> elements per quantization block, from the pinned GGML registry.
BLOCK_ELEMENTS = {name: block for _id, (block, _bytes, name) in GGML_TYPES.items()}


def load_schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text())  # type: ignore[no-any-return]


def load_fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text())  # type: ignore[no-any-return]


def validator() -> jsonschema.Draft202012Validator:
    return jsonschema.Draft202012Validator(load_schema())


def semantic_errors(doc: dict) -> list[str]:
    """Checks the schema cannot express: offset alignment and registry block size."""
    errors = []
    for tensor in doc.get("tensors", []):
        if tensor["offset"] % tensor["alignment"]:
            errors.append(
                f"{tensor['name']}: offset {tensor['offset']} not aligned to {tensor['alignment']}"
            )
        expected = BLOCK_ELEMENTS[tensor["type"]]
        if tensor["block"] != expected:
            errors.append(
                f"{tensor['name']}: block {tensor['block']} != registry {expected} for {tensor['type']}"
            )
    return errors


class ModelManifestTests(unittest.TestCase):
    def test_schema_is_valid_draft202012(self) -> None:
        jsonschema.Draft202012Validator.check_schema(load_schema())

    def test_valid_fixture_validates_and_passes_semantics(self) -> None:
        doc = load_fixture("model-manifest-valid.json")
        validator().validate(doc)
        self.assertEqual(semantic_errors(doc), [])

    def test_missing_hash_rejected(self) -> None:
        with self.assertRaises(jsonschema.ValidationError):
            validator().validate(load_fixture("model-manifest-invalid-missing-hash.json"))

    def test_unknown_type_rejected(self) -> None:
        with self.assertRaises(jsonschema.ValidationError):
            validator().validate(load_fixture("model-manifest-invalid-unknown-type.json"))

    def test_negative_shape_rejected(self) -> None:
        with self.assertRaises(jsonschema.ValidationError):
            validator().validate(load_fixture("model-manifest-invalid-negative-shape.json"))

    def test_misaligned_offset_rejected_semantically(self) -> None:
        doc = load_fixture("model-manifest-invalid-misaligned-offset.json")
        validator().validate(doc)  # structurally valid
        self.assertTrue(semantic_errors(doc))

    def test_unknown_field_rejected(self) -> None:
        doc = copy.deepcopy(load_fixture("model-manifest-valid.json"))
        doc["extra"] = True
        with self.assertRaises(jsonschema.ValidationError):
            validator().validate(doc)

    def test_registry_block_size_mismatch_rejected_semantically(self) -> None:
        doc = copy.deepcopy(load_fixture("model-manifest-valid.json"))
        doc["tensors"][1]["block"] = 32  # IQ3_S is 256 elements per block
        validator().validate(doc)
        self.assertTrue(semantic_errors(doc))


if __name__ == "__main__":
    unittest.main()
