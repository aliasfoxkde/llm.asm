import copy
import json
import unittest
from pathlib import Path
from typing import Any

from validate_inkling_sidecar import validate_sidecar

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/history/evidence"


def read(path):
    raw = path.read_bytes()
    return raw, json.loads(raw)


class SerializedInklingSidecarTests(unittest.TestCase):
    inventory_raw: Any
    inventory: Any
    manifest: Any
    metadata: Any
    sidecar: Any

    @classmethod
    def setUpClass(cls):
        cls.inventory_raw, cls.inventory = read(
            EVIDENCE / "2026-12-04-t5500-inkling-iq3s-runtime-tensors.json"
        )
        _, cls.manifest = read(EVIDENCE / "2026-12-04-inkling-model-manifest.json")
        _, cls.metadata = read(EVIDENCE / "2026-12-05-p1-123-metadata-validation-iq3s.json")
        _, cls.sidecar = read(EVIDENCE / "2026-12-05-p1-132-inkling-sidecar-v1.json")

    def test_serialized_sidecar_matches_all_source_records(self):
        result = validate_sidecar(
            self.manifest, self.inventory, self.inventory_raw, self.metadata, self.sidecar
        )
        self.assertEqual(result["tensor_count"], 704)
        self.assertTrue(result["all_tensor_records_match"])
        self.assertFalse(result["runtime_executable"])

    def test_rejects_unknown_version(self):
        sidecar = copy.deepcopy(self.sidecar)
        sidecar["version"] = 2
        with self.assertRaisesRegex(ValueError, "unsupported sidecar"):
            validate_sidecar(
                self.manifest, self.inventory, self.inventory_raw, self.metadata, sidecar
            )

    def test_rejects_tensor_tampering_and_duplicate_names(self):
        sidecar = copy.deepcopy(self.sidecar)
        sidecar["tensors"][0]["ggml_type_id"] += 1
        with self.assertRaisesRegex(ValueError, "differs from source"):
            validate_sidecar(
                self.manifest, self.inventory, self.inventory_raw, self.metadata, sidecar
            )
        sidecar = copy.deepcopy(self.sidecar)
        sidecar["tensors"][1]["source_name"] = sidecar["tensors"][0]["source_name"]
        with self.assertRaisesRegex(ValueError, "differs from source"):
            validate_sidecar(
                self.manifest, self.inventory, self.inventory_raw, self.metadata, sidecar
            )

    def test_rejects_execution_claims_and_bad_ranges(self):
        sidecar = copy.deepcopy(self.sidecar)
        sidecar["execution"]["executable"] = True
        with self.assertRaisesRegex(ValueError, "execution claims"):
            validate_sidecar(
                self.manifest, self.inventory, self.inventory_raw, self.metadata, sidecar
            )
        sidecar = copy.deepcopy(self.sidecar)
        sidecar["tensors"][0]["source_offset"] = sidecar["source"]["file_size"] - 1
        with self.assertRaisesRegex(ValueError, "differs from source"):
            validate_sidecar(
                self.manifest, self.inventory, self.inventory_raw, self.metadata, sidecar
            )

    def test_rejects_inventory_and_manifest_identity_drift(self):
        sidecar = copy.deepcopy(self.sidecar)
        sidecar["source"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "source identity"):
            validate_sidecar(
                self.manifest, self.inventory, self.inventory_raw, self.metadata, sidecar
            )
        manifest = copy.deepcopy(self.manifest)
        manifest["base_model"]["revision"] = "0" * 40
        with self.assertRaisesRegex(ValueError, "manifest model revision"):
            validate_sidecar(
                manifest, self.inventory, self.inventory_raw, self.metadata, self.sidecar
            )


if __name__ == "__main__":
    unittest.main()
