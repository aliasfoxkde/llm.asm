import copy
import json
import unittest
from pathlib import Path
from typing import Any

from validate_inkling_vllm_adapter_names import validate_names

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/history/evidence"


def read(path):
    raw = path.read_bytes()
    return raw, json.loads(raw)


class VllmAdapterNameTests(unittest.TestCase):
    root_config: Any
    vllm_raw: Any
    vllm_config: Any
    inventory_raw: Any
    inventory: Any

    @classmethod
    def setUpClass(cls):
        _, cls.root_config = read(EVIDENCE / "2026-12-05-p1-134-upstream-adapter-config.json")
        cls.vllm_raw, cls.vllm_config = read(
            EVIDENCE / "2026-12-05-p1-135-vllm-adapter-config.json"
        )
        cls.inventory_raw, cls.inventory = read(
            EVIDENCE / "2026-12-04-inkling-pi-vllm-adapter-tensors.json"
        )

    def test_exact_vllm_target_to_inventory_name_match(self):
        result = validate_names(
            self.root_config, self.vllm_config, self.vllm_raw, self.inventory, self.inventory_raw
        )
        self.assertEqual(
            result["tensor_count_by_family"], {"wk_dv": 48, "wo_ud": 48, "wq_du": 48, "wv_dv": 48}
        )
        self.assertTrue(result["vllm_config_matches_inventory_names"])
        self.assertFalse(result["canonical_peft_target_crosswalk_verified"])

    def test_rejects_changed_target_family(self):
        config = copy.deepcopy(self.vllm_config)
        config["target_modules"][0] = "other_projection"
        with self.assertRaisesRegex(ValueError, "differs from inventoried"):
            validate_names(
                self.root_config, config, self.vllm_raw, self.inventory, self.inventory_raw
            )

    def test_rejects_config_and_revision_drift(self):
        config = copy.deepcopy(self.vllm_config)
        config["lora_alpha"] = 32
        with self.assertRaisesRegex(ValueError, "config mismatch"):
            validate_names(
                self.root_config, config, self.vllm_raw, self.inventory, self.inventory_raw
            )
        inventory = copy.deepcopy(self.inventory)
        inventory["revision"] = "0" * 40
        with self.assertRaisesRegex(ValueError, "pinned adapter revision"):
            validate_names(
                self.root_config, self.vllm_config, self.vllm_raw, inventory, self.inventory_raw
            )


if __name__ == "__main__":
    unittest.main()
