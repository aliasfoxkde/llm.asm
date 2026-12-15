import copy
import json
import unittest
from pathlib import Path
from typing import Any

from validate_inkling_adapter_base_fingerprint import validate_fingerprint

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/history/evidence"


class AdapterBaseFingerprintTests(unittest.TestCase):
    config: Any
    evidence: Any

    @classmethod
    def setUpClass(cls):
        cls.evidence = json.loads(
            (EVIDENCE / "2026-12-05-p1-136-adapter-base-fingerprint.json").read_text()
        )
        cls.config = json.loads(
            (EVIDENCE / "2026-12-05-p1-134-upstream-adapter-config.json").read_text()
        )

    def test_public_weight_content_stable_but_training_commit_unresolved(self):
        result = validate_fingerprint(self.evidence, self.config)
        self.assertEqual(result["public_revisions_checked"], 5)
        self.assertEqual(
            result["base_weight_lfs_oid"],
            "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1",
        )
        self.assertFalse(result["training_commit_resolved"])

    def test_rejects_post_publication_or_changed_weight_object(self):
        evidence = copy.deepcopy(self.evidence)
        evidence["base_snapshots_at_or_before_adapter_publication"][0]["commit_date"] = (
            "2026-12-02T00:00:00Z"
        )
        with self.assertRaisesRegex(ValueError, "after the adapter"):
            validate_fingerprint(evidence, self.config)
        evidence = copy.deepcopy(self.evidence)
        evidence["base_snapshots_at_or_before_adapter_publication"][1]["weight_lfs_oid"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "content changed"):
            validate_fingerprint(evidence, self.config)

    def test_rejects_missing_revision_null_caveat(self):
        config = copy.deepcopy(self.config)
        config["revision"] = "1" * 40
        with self.assertRaisesRegex(ValueError, "pins a base revision"):
            validate_fingerprint(self.evidence, config)


if __name__ == "__main__":
    unittest.main()
