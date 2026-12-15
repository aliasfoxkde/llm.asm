import json
import unittest
from pathlib import Path
from typing import Any

from verify_inkling_gguf_reader_all import collect_expected_hashes, compare_hashes

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/history/evidence"


class FullReaderSweepTests(unittest.TestCase):
    expected: Any
    inventory: Any

    @classmethod
    def setUpClass(cls):
        cls.inventory = json.loads(
            (EVIDENCE / "2026-12-04-t5500-inkling-iq3s-runtime-tensors.json").read_text()
        )
        cls.expected = collect_expected_hashes(cls.inventory, EVIDENCE)

    def test_all_704_expected_oracle_hashes_resolve(self):
        self.assertEqual(len(self.expected), 704)
        self.assertTrue(all(len(value) == 64 for value in self.expected.values()))

    def test_all_matching_hashes_pass(self):
        result = compare_hashes(self.expected, dict(self.expected))
        self.assertIs(result["all_decoded_hashes_match_oracles"], True)

    def test_missing_tensor_hash_rejected(self):
        observed = dict(self.expected)
        observed.pop(next(iter(observed)))
        with self.assertRaisesRegex(ValueError, "names differ"):
            compare_hashes(self.expected, observed)

    def test_decoded_hash_mismatch_rejected(self):
        observed = dict(self.expected)
        observed[next(iter(observed))] = "0" * 64
        with self.assertRaisesRegex(ValueError, "hashes differ"):
            compare_hashes(self.expected, observed)


if __name__ == "__main__":
    unittest.main()
