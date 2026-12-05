import copy
import json
import unittest
from pathlib import Path

from inkling_tensor_views import InklingTensorCatalog


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/history/evidence"


def load(name):
    return json.loads((EVIDENCE / name).read_text())


class InklingTensorViewTests(unittest.TestCase):
    def setUp(self):
        self.manifest = load("2026-12-04-inkling-model-manifest.json")
        self.inventory = load("2026-12-04-t5500-inkling-iq3s-runtime-tensors.json")
        self.sidecar = load("2026-12-05-p1-132-inkling-sidecar-v1.json")
        self.role_map = load("2026-12-05-p1-122-inkling-tensor-role-map.json")

    def catalog(self, sidecar=None, inventory=None, role_map=None):
        return InklingTensorCatalog.from_evidence(
            self.manifest, inventory or self.inventory, sidecar or self.sidecar,
            role_map or self.role_map,
        )

    def test_actual_pinned_inventory_has_complete_read_only_views(self):
        catalog = self.catalog()
        self.assertEqual(len(catalog), 704)
        self.assertFalse(catalog.runtime_executable)
        self.assertFalse(catalog.payloads_read)
        self.assertIn(42, catalog.summary()["raw_ggml_type_ids"])
        output = catalog.get("output.weight")
        self.assertEqual(output.ggml_type_id, 13)
        self.assertEqual(output.shape, (2304, 201024))
        self.assertFalse(output.runtime_supported)

    def test_unknown_tensor_name_rejected(self):
        with self.assertRaisesRegex(KeyError, "not present"):
            self.catalog().get("missing.tensor")

    def test_duplicate_sidecar_name_rejected(self):
        bad = copy.deepcopy(self.sidecar)
        bad["tensors"][1]["source_name"] = bad["tensors"][0]["source_name"]
        with self.assertRaisesRegex(ValueError, "unknown, duplicate"):
            self.catalog(sidecar=bad)

    def test_raw_type_drift_rejected(self):
        bad = copy.deepcopy(self.sidecar)
        bad["tensors"][0]["ggml_type_id"] = 999
        with self.assertRaisesRegex(ValueError, "differs from source inventory"):
            self.catalog(sidecar=bad)

    def test_out_of_file_range_rejected(self):
        bad = copy.deepcopy(self.sidecar)
        bad["tensors"][0]["source_offset"] = bad["source"]["file_size"] + 8
        with self.assertRaisesRegex(ValueError, "differs from source inventory"):
            self.catalog(sidecar=bad)

    def test_executable_role_map_rejected(self):
        bad = copy.deepcopy(self.role_map)
        bad["mappings"][0]["runtime_supported"] = True
        with self.assertRaisesRegex(ValueError, "executable tensor view"):
            self.catalog(role_map=bad)


if __name__ == "__main__":
    unittest.main()
