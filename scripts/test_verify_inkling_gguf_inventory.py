import copy
import json
import unittest
from pathlib import Path
from typing import Any

from verify_inkling_gguf_inventory import validate_inventory

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/history/evidence"


def load(name):
    return json.loads((EVIDENCE / name).read_text())


class LocalGGUFInventoryTests(unittest.TestCase):
    coverage: dict[str, Any]
    inventory: dict[str, Any]
    parsed: Any
    source_validation: dict[str, Any]

    def setUp(self):
        self.inventory = load("2026-12-04-t5500-inkling-iq3s-runtime-tensors.json")
        self.source_validation = load("2026-12-05-p1-145-actual-raw-payload-range.json")
        self.coverage = load("2026-12-05-p1-90-quant-coverage-refresh.json")
        self.parsed = {
            item["name"]: {
                "shape": tuple(reversed(item["shape"])),
                "type": item["type_id"],
                "start": item["offset"],
                "nbytes": item["byte_size"],
            }
            for item in self.inventory["tensors"]
        }

    def validate(self, inventory=None, parsed=None, source=None):
        return validate_inventory(
            inventory or self.inventory,
            parsed or self.parsed,
            self.inventory["gguf_version"],
            self.inventory["file_size"],
            source or self.source_validation,
            self.coverage,
        )

    def test_all_pinned_records_match(self):
        result = self.validate()
        self.assertEqual(result["tensor_count"], 704)
        self.assertIs(result["all_names_shapes_types_offsets_and_sizes_match"], True)
        self.assertIs(result["payload_data_read_by_sweep"], False)
        self.assertIs(result["all_type_decoder_and_reader_oracle_coverage_complete"], True)

    def test_missing_tensor_rejected(self):
        bad = dict(self.parsed)
        bad.pop(next(iter(bad)))
        with self.assertRaisesRegex(ValueError, "names/count"):
            self.validate(parsed=bad)

    def test_tensor_offset_mutation_rejected(self):
        bad = copy.deepcopy(self.parsed)
        name = next(iter(bad))
        bad[name]["start"] += 1
        with self.assertRaisesRegex(ValueError, "header differs"):
            self.validate(parsed=bad)

    def test_source_identity_mismatch_rejected(self):
        bad = copy.deepcopy(self.source_validation)
        bad["source_sha256_verified"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "full-file validation"):
            self.validate(source=bad)

    def test_incomplete_decoder_coverage_rejected(self):
        bad = copy.deepcopy(self.coverage)
        audit = bad["artifacts"][0]
        audit["types"][0]["complete_reader_actual_parity"] = False
        from verify_inkling_gguf_inventory import validate_inventory as validate

        with self.assertRaisesRegex(ValueError, "coverage is incomplete"):
            validate(
                self.inventory,
                self.parsed,
                self.inventory["gguf_version"],
                self.inventory["file_size"],
                self.source_validation,
                bad,
            )


if __name__ == "__main__":
    unittest.main()
