import copy
import json
import unittest
from pathlib import Path

from verify_inkling_logits_fixture import validate_fixture


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/history/evidence"


def load(name):
    return json.loads((EVIDENCE / name).read_text())


class FixtureValidationTests(unittest.TestCase):
    def setUp(self):
        self.fixture = load("2026-12-04-t5500-inkling-logits-fixtures.json")
        self.model = load("2026-12-04-inkling-model-manifest.json")
        self.tokenizer = load("2026-12-05-p1-128-inkling-model-input-contract.json")
        self.base = (EVIDENCE / "2026-12-04-t5500-inkling-base-topk.tsv").read_bytes()
        self.adapter = (EVIDENCE / "2026-12-04-t5500-inkling-pi-adapter-topk.tsv").read_bytes()

    def test_pinned_reference_fixtures_are_consistent(self):
        result = validate_fixture(self.fixture, self.model, self.tokenizer, self.base, self.adapter)
        self.assertEqual(result["base_fixture"]["positions"], [0, 1, 2])
        self.assertEqual(result["adapter_fixture"]["top_k"], 16)
        self.assertIs(result["reference_only"], True)
        self.assertIs(result["llm_asm_inference_performed"], False)
        self.assertIs(result["quality_evaluated"], False)

    def test_model_hash_drift_rejected(self):
        bad = copy.deepcopy(self.fixture)
        bad["model"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "base model identity"):
            validate_fixture(bad, self.model, self.tokenizer, self.base, self.adapter)

    def test_token_fixture_drift_rejected(self):
        bad = copy.deepcopy(self.tokenizer)
        bad["tokenizer"]["fixture_token_ids"][0] += 1
        with self.assertRaisesRegex(ValueError, "tokenization"):
            validate_fixture(self.fixture, self.model, bad, self.base, self.adapter)

    def test_adapter_payload_drift_rejected(self):
        with self.assertRaisesRegex(ValueError, "TSV hash"):
            validate_fixture(
                self.fixture, self.model, self.tokenizer, self.base, self.adapter + b"\n"
            )

    def test_fixture_cannot_claim_gpu_execution(self):
        bad = copy.deepcopy(self.fixture)
        bad["runtime"]["backend"] = "CUDA"
        with self.assertRaisesRegex(ValueError, "CPU-only"):
            validate_fixture(bad, self.model, self.tokenizer, self.base, self.adapter)


if __name__ == "__main__":
    unittest.main()
