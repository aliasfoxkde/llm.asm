import json
import unittest
from pathlib import Path
from typing import Any

from build_inkling_sidecar import build_sidecar

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/history/evidence"


def read(name):
    path = EVIDENCE / name
    return path.read_bytes(), json.loads(path.read_text())


class InklingSidecarTests(unittest.TestCase):
    report: Any
    inventory_raw: Any
    inventory: Any
    manifest: Any

    @classmethod
    def setUpClass(cls):
        cls.inventory_raw, cls.inventory = read(
            "2026-12-04-t5500-inkling-iq3s-runtime-tensors.json"
        )
        _, cls.manifest = read("2026-12-04-inkling-model-manifest.json")
        _, report = read("2026-12-05-p1-123-metadata-validation-iq3s.json")
        cls.report = report

    def test_builds_complete_non_executable_source_map(self):
        sidecar = build_sidecar(self.manifest, self.inventory, self.inventory_raw, self.report)
        self.assertEqual(len(sidecar["tensors"]), 704)
        self.assertFalse(sidecar["execution"]["executable"])
        self.assertFalse(sidecar["execution"]["payload_transformed"])
        self.assertEqual(
            sidecar["source"]["sha256"],
            "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb",
        )
        original = self.inventory["tensors"][0]
        mapped = sidecar["tensors"][0]
        self.assertEqual(
            (
                mapped["source_name"],
                mapped["shape"],
                mapped["ggml_type_id"],
                mapped["source_offset"],
                mapped["byte_size"],
            ),
            (
                original["name"],
                original["shape"],
                original["type_id"],
                original["offset"],
                original["byte_size"],
            ),
        )
        self.assertTrue(all(item["runtime_supported"] is False for item in sidecar["tensors"]))

    def test_rejects_unpinned_manifest_revision(self):
        manifest = json.loads(json.dumps(self.manifest))
        manifest["base_model"]["revision"] = "0" * 40
        with self.assertRaisesRegex(ValueError, "pinned Inkling"):
            build_sidecar(manifest, self.inventory, self.inventory_raw, self.report)

    def test_rejects_wrong_inventory_size_or_duplicate_tensor(self):
        inventory = json.loads(json.dumps(self.inventory))
        inventory["file_size"] -= 1
        with self.assertRaisesRegex(ValueError, "size"):
            build_sidecar(self.manifest, inventory, self.inventory_raw, self.report)
        inventory = json.loads(json.dumps(self.inventory))
        inventory["tensors"][1]["name"] = inventory["tensors"][0]["name"]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            build_sidecar(self.manifest, inventory, self.inventory_raw, self.report)

    def test_rejects_out_of_file_source_range(self):
        inventory = json.loads(json.dumps(self.inventory))
        inventory["tensors"][0]["offset"] = inventory["file_size"] - 1
        with self.assertRaisesRegex(ValueError, "range"):
            build_sidecar(self.manifest, inventory, self.inventory_raw, self.report)

    def test_output_matches_json_schema_when_validator_is_installed(self):
        try:
            import jsonschema
        except ImportError:
            self.skipTest("optional jsonschema package is unavailable")
        schema = json.loads((ROOT / "docs/formats/inkling-sidecar-v1.schema.json").read_text())
        sidecar = build_sidecar(self.manifest, self.inventory, self.inventory_raw, self.report)
        jsonschema.validate(sidecar, schema)


if __name__ == "__main__":
    unittest.main()
