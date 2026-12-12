import copy
import json
import unittest
from pathlib import Path

from check_inkling_execution_contract import validate

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = json.loads(
    (ROOT / "docs/history/evidence/2026-12-04-p1-39-full-tensor-contract.json").read_text()
)
INVENTORY = json.loads(
    (
        ROOT / "docs/history/evidence/2026-12-04-p1-24-inkling-full-inventory-summary.json"
    ).read_text()
)
FULL = json.loads(
    (ROOT / "docs/history/evidence/2026-12-04-t5500-inkling-iq3s-runtime-tensors.json").read_text()
)


class ExecutionContractTests(unittest.TestCase):
    def test_pinned_inventory_covered(self):
        result = validate(CONTRACT, INVENTORY, FULL)
        self.assertEqual(result["layer_tensors"], 699)
        self.assertEqual(result["tensor_records"], 704)

    def test_missing_family_rejected(self):
        broken = copy.deepcopy(CONTRACT)
        broken["layer_families"].pop()
        with self.assertRaisesRegex(ValueError, "family coverage mismatch"):
            validate(broken, INVENTORY, FULL)

    def test_incorrect_layer_coverage_rejected(self):
        broken = copy.deepcopy(CONTRACT)
        broken["layer_families"][0]["layers"].pop()
        with self.assertRaisesRegex(ValueError, "layer coverage mismatch"):
            validate(broken, INVENTORY, FULL)

    def test_global_record_metadata_mismatch_rejected(self):
        broken = copy.deepcopy(CONTRACT)
        broken["global_tensors"][0]["byte_size"] += 1
        with self.assertRaisesRegex(ValueError, "global tensor metadata mismatch"):
            validate(broken, INVENTORY, FULL)

    def test_missing_global_rejected(self):
        broken = copy.deepcopy(CONTRACT)
        broken["global_tensors"].pop()
        with self.assertRaisesRegex(ValueError, "global tensor name coverage mismatch"):
            validate(broken, INVENTORY, FULL)

    def test_missing_layer_record_rejected(self):
        broken = copy.deepcopy(CONTRACT)
        broken["layer_families"][0]["records"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete tensor records"):
            validate(broken, INVENTORY, FULL)

    def test_layer_record_metadata_mismatch_rejected(self):
        broken = copy.deepcopy(CONTRACT)
        broken["layer_families"][0]["records"][0]["byte_size"] += 1
        with self.assertRaisesRegex(ValueError, "layer tensor metadata mismatch"):
            validate(broken, INVENTORY, FULL)

    def test_runtime_claim_rejected(self):
        broken = copy.deepcopy(CONTRACT)
        broken["runtime_executable"] = True
        with self.assertRaisesRegex(ValueError, "non-executable"):
            validate(broken, INVENTORY, FULL)


if __name__ == "__main__":
    unittest.main()
