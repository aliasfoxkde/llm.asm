import json
import unittest
from pathlib import Path

from compare_inkling_topk import compare_candidate, parse_reference


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/history/evidence"


def load(name):
    return json.loads((EVIDENCE / name).read_text())


class TopKComparisonTests(unittest.TestCase):
    def setUp(self):
        self.fixture = load("2026-12-04-t5500-inkling-logits-fixtures.json")
        self.model = load("2026-12-04-inkling-model-manifest.json")
        self.tokenizer = load("2026-12-05-p1-128-inkling-model-input-contract.json")
        self.base = (EVIDENCE / "2026-12-04-t5500-inkling-base-topk.tsv").read_bytes()
        self.adapter_tsv = (EVIDENCE / "2026-12-04-t5500-inkling-pi-adapter-topk.tsv").read_bytes()

    def candidate(self, mode="base"):
        adapter = self.fixture["adapter"] if mode == "adapter" else None
        raw = self.base if mode == "base" else self.adapter_tsv
        ref = parse_reference(raw)
        return {
            "schema": "llm.asm.inkling-topk-candidate",
            "schema_version": 1,
            "runtime": {"engine": "llm.asm", "build_commit": "test"},
            "model": {
                "file": self.fixture["model"]["file"],
                "sha256": self.fixture["model"]["sha256"],
            },
            "adapter": (
                {"file": adapter["file"], "sha256": adapter["sha256"], "scale": adapter["scale"]}
                if adapter
                else {"file": None, "sha256": None, "scale": 0.0}
            ),
            "input": {"token_ids": self.fixture["input"]["token_ids"]},
            "outputs": [
                {"position": pos, "topk": rows["topk"], "greedy_token_id": rows["greedy"]}
                for pos, rows in sorted(ref.items())
            ],
        }

    def compare(self, candidate, mode="base", atol=0.0):
        return compare_candidate(
            candidate,
            mode,
            self.fixture,
            self.model,
            self.tokenizer,
            self.base,
            self.adapter_tsv,
            atol,
            0.0,
        )

    def test_base_and_adapter_exact_goldens_pass(self):
        for mode in ("base", "adapter"):
            result = self.compare(self.candidate(mode), mode)
            self.assertEqual(result["logits_compared"], 48)
            self.assertIs(result["candidate_execution_performed"], False)

    def test_logit_outside_tolerance_rejected(self):
        bad = self.candidate()
        bad["outputs"][0]["topk"][0]["logit"] += 0.01
        with self.assertRaisesRegex(ValueError, "tolerance"):
            self.compare(bad)

    def test_wrong_model_identity_rejected(self):
        bad = self.candidate()
        bad["model"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "runtime, model identity"):
            self.compare(bad)

    def test_wrong_adapter_mode_rejected(self):
        with self.assertRaisesRegex(ValueError, "adapter identity"):
            self.compare(self.candidate("base"), "adapter")

    def test_nonfinite_or_negative_tolerance_rejected(self):
        for value in (-1.0, float("inf")):
            with self.assertRaisesRegex(ValueError, "finite nonnegative"):
                compare_candidate(
                    self.candidate(),
                    "base",
                    self.fixture,
                    self.model,
                    self.tokenizer,
                    self.base,
                    self.adapter_tsv,
                    value,
                    0.0,
                )


if __name__ == "__main__":
    unittest.main()
