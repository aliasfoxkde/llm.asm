import copy
import json
import unittest
from pathlib import Path
from typing import Any

from validate_inkling_adapter_inventory import validate_adapter

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/history/evidence"


def read(path):
    raw = path.read_bytes()
    return raw, json.loads(raw)


class InklingAdapterMetadataTests(unittest.TestCase):
    manifest_raw: Any
    manifest: Any
    config_raw: Any
    config: Any
    inventory_raw: Any
    inventory: Any

    @classmethod
    def setUpClass(cls):
        cls.manifest_raw, cls.manifest = read(EVIDENCE / "2026-12-04-inkling-model-manifest.json")
        cls.config_raw, cls.config = read(
            EVIDENCE / "2026-12-05-p1-134-upstream-adapter-config.json"
        )
        cls.inventory_raw, cls.inventory = read(
            EVIDENCE / "2026-12-04-inkling-pi-vllm-adapter-tensors.json"
        )

    def test_reconciles_all_pinned_adapter_metadata(self):
        result = validate_adapter(
            self.manifest, self.config, self.config_raw, self.inventory, self.inventory_raw
        )
        self.assertEqual(result["tensor_count"], 192)
        self.assertEqual(result["layers_covered"], 24)
        self.assertTrue(result["vllm_file_size_matches_payload_and_header"])
        self.assertIsNone(result["base_model_revision_in_adapter_config"])
        self.assertFalse(result["runtime_executable"])

    def test_rejects_base_model_or_lora_config_drift(self):
        config = copy.deepcopy(self.config)
        config["base_model_name_or_path"] = "other/model"
        with self.assertRaisesRegex(ValueError, "base-model identity"):
            validate_adapter(
                self.manifest, config, self.config_raw, self.inventory, self.inventory_raw
            )
        config = copy.deepcopy(self.config)
        config["r"] = 16
        with self.assertRaisesRegex(ValueError, "PEFT config"):
            validate_adapter(
                self.manifest, config, self.config_raw, self.inventory, self.inventory_raw
            )

    def test_rejects_tensor_coverage_or_shape_drift(self):
        inventory = copy.deepcopy(self.inventory)
        inventory["tensors"].pop(next(iter(inventory["tensors"])))
        with self.assertRaisesRegex(ValueError, "192-tensor"):
            validate_adapter(
                self.manifest, self.config, self.config_raw, inventory, self.inventory_raw
            )
        inventory = copy.deepcopy(self.inventory)
        key = next(name for name in inventory["tensors"] if ".lora_A." in name)
        inventory["tensors"][key]["shape"][0] = 16
        with self.assertRaisesRegex(ValueError, "factor rank"):
            validate_adapter(
                self.manifest, self.config, self.config_raw, inventory, self.inventory_raw
            )

    def test_rejects_payload_offset_and_inventory_revision_drift(self):
        inventory = copy.deepcopy(self.inventory)
        key = next(iter(inventory["tensors"]))
        inventory["tensors"][key]["data_offsets"][0] += 8
        with self.assertRaisesRegex(ValueError, "gap/overlap"):
            validate_adapter(
                self.manifest, self.config, self.config_raw, inventory, self.inventory_raw
            )
        inventory = copy.deepcopy(self.inventory)
        inventory["revision"] = "0" * 40
        with self.assertRaisesRegex(ValueError, "pinned adapter revision"):
            validate_adapter(
                self.manifest, self.config, self.config_raw, inventory, self.inventory_raw
            )


if __name__ == "__main__":
    unittest.main()
