#!/usr/bin/env python3
"""Offline tests for the pinned, non-executable Inkling tokenizer/conversion boundary."""

import copy
import json
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from inkling_model_input_contract import build_contract, validate_contract


ROOT = pathlib.Path(__file__).resolve().parents[1]


def inputs():
    evidence = ROOT / "docs/history/evidence"
    proposal = json.loads(
        (evidence / "2026-12-04-p1-23-inkling-runtime-schema-proposal.json").read_text()
    )
    manifest = json.loads((evidence / "2026-12-04-inkling-model-manifest.json").read_text())
    fixture = json.loads(
        (evidence / "2026-12-05-p1-124-tokenizer-fixture-validation.json").read_text()
    )
    return proposal, manifest, fixture


class InklingModelInputContractTest(unittest.TestCase):
    def test_pinned_contract_binds_tokenizer_and_template_without_enabling_runtime(self):
        proposal, manifest, fixture = inputs()
        contract = build_contract(proposal, manifest, fixture, "a" * 64)
        validate_contract(contract)
        self.assertFalse(contract["runtime_executable"])
        self.assertFalse(contract["chat_template"]["rendered"])
        self.assertEqual(
            contract["tokenizer"]["fixture_token_ids"], [1775, 149884, 220, 16, 196986, 220, 16, 30]
        )
        self.assertEqual(contract["source_gguf_sha256"], proposal["source_gguf_sha256"])

    def test_rejects_tokenizer_or_template_digest_drift(self):
        proposal, manifest, fixture = inputs()
        fixture["tokenizer_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "tokenizer_sha256"):
            build_contract(proposal, manifest, fixture)

    def test_rejects_fixture_revision_or_unverified_claims(self):
        proposal, manifest, fixture = inputs()
        fixture["model_revision"] = "0" * 40
        with self.assertRaisesRegex(ValueError, "model_revision"):
            build_contract(proposal, manifest, fixture)
        fixture["model_revision"] = manifest["base_model"]["revision"]
        fixture["matches_upstream_fixture"] = False
        with self.assertRaisesRegex(ValueError, "incomplete"):
            build_contract(proposal, manifest, fixture)

    def test_rejects_wrong_architecture_and_executable_proposals(self):
        proposal, manifest, fixture = inputs()
        wrong = copy.deepcopy(proposal)
        wrong["architecture"] = "qwen3"
        with self.assertRaisesRegex(ValueError, "architecture/revision"):
            build_contract(wrong, manifest, fixture)
        executable = copy.deepcopy(proposal)
        executable["runtime_executable"] = True
        with self.assertRaisesRegex(ValueError, "non-executable"):
            build_contract(executable, manifest, fixture)

    def test_rejects_token_ids_outside_model_vocabulary(self):
        proposal, manifest, fixture = inputs()
        fixture["token_ids"] = [manifest["base_model"]["config"]["vocab_size"]]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            build_contract(proposal, manifest, fixture)
        contract = build_contract(*inputs())
        contract["tokenizer"]["fixture_token_ids"] = [contract["vocab_size"]]
        with self.assertRaisesRegex(ValueError, "exceed"):
            validate_contract(contract)


if __name__ == "__main__":
    unittest.main()
