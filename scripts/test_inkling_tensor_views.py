import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from inkling_tensor_views import (
    InklingTensorCatalog,
    TensorView,
    VerifiedTensorPayloads,
)
from verify_inkling_payload_range import sample_tensor

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/history/evidence"


def load(name):
    return json.loads((EVIDENCE / name).read_text())


class InklingTensorViewTests(unittest.TestCase):
    inventory: dict[str, Any]
    manifest: dict[str, Any]
    role_map: dict[str, Any]
    sidecar: dict[str, Any]

    def setUp(self):
        self.manifest = load("2026-12-04-inkling-model-manifest.json")
        self.inventory = load("2026-12-04-t5500-inkling-iq3s-runtime-tensors.json")
        self.sidecar = load("2026-12-05-p1-132-inkling-sidecar-v1.json")
        self.role_map = load("2026-12-05-p1-122-inkling-tensor-role-map.json")

    def catalog(self, sidecar=None, inventory=None, role_map=None):
        return InklingTensorCatalog.from_evidence(
            self.manifest,
            inventory or self.inventory,
            sidecar or self.sidecar,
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

    def test_rank_shape_and_overflow_range_drift_rejected(self):
        for field, value in (
            ("rank", 999),
            ("shape", [1]),
            ("source_offset", 1 << 128),
            ("byte_size", 1 << 128),
        ):
            with self.subTest(field=field):
                bad = copy.deepcopy(self.sidecar)
                bad["tensors"][0][field] = value
                with self.assertRaisesRegex(ValueError, "differs from source inventory"):
                    self.catalog(sidecar=bad)

    def test_missing_or_extra_tensor_rejected(self):
        for mutate in (
            lambda tensors: tensors.pop(),
            lambda tensors: tensors.append(copy.deepcopy(tensors[0])),
        ):
            with self.subTest(size="mutated"):
                bad = copy.deepcopy(self.sidecar)
                mutate(bad["tensors"])
                with self.assertRaisesRegex(ValueError, "same 704 names"):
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

    def payload_catalog(self, payload):
        source_bytes = bytes(32) + payload
        view = TensorView(
            "test.weight",
            (8,),
            1,
            999,
            "FUTURE_RAW_TYPE",
            32,
            0,
            len(payload),
            32,
            "synthetic source tensor",
        )
        return InklingTensorCatalog(
            {
                "file": "fixture.gguf",
                "sha256": hashlib.sha256(source_bytes).hexdigest(),
                "file_size": len(source_bytes),
            },
            {"name": "inkling2_loop"},
            [view],
            "inventory",
            "sidecar",
        )

    def test_verified_raw_range_read_and_chunking(self):
        payload = bytes(range(37))
        catalog = self.payload_catalog(payload)
        with tempfile.NamedTemporaryFile() as file:
            file.write(bytes(32) + payload)
            file.flush()
            with VerifiedTensorPayloads(catalog, file.name, hash_block_bytes=7) as reader:
                self.assertGreaterEqual(reader.fileno(), 0)
                self.assertEqual(reader.verify_identity().st_size, 32 + len(payload))
                self.assertEqual(reader.read_range("test.weight", 3, 11), payload[3:14])
                self.assertEqual(b"".join(reader.iter_chunks("test.weight", 8)), payload)
        self.assertTrue(catalog.payloads_read)

    def test_hash_mismatch_and_truncated_ranges_rejected(self):
        payload = b"payload"
        catalog = self.payload_catalog(payload)
        with tempfile.NamedTemporaryFile() as file:
            file.write(b"x" * (32 + len(payload)))
            file.flush()
            with self.assertRaisesRegex(ValueError, "SHA256"):
                VerifiedTensorPayloads(catalog, file.name)
        with tempfile.NamedTemporaryFile() as file:
            file.write(bytes(32) + payload)
            file.flush()
            with VerifiedTensorPayloads(catalog, file.name) as reader:
                with self.assertRaisesRegex(ValueError, "outside"):
                    reader.read_range("test.weight", 6, 2)
                with self.assertRaisesRegex(ValueError, "chunk size"):
                    list(reader.iter_chunks("test.weight", 0))

    def test_wrong_file_size_rejected(self):
        catalog = self.payload_catalog(b"payload")
        with tempfile.NamedTemporaryFile() as file:
            file.write(b"small")
            file.flush()
            with self.assertRaisesRegex(ValueError, "byte size"):
                VerifiedTensorPayloads(catalog, file.name)

    def test_source_mutation_after_hash_rejected(self):
        payload = b"stable"
        catalog = self.payload_catalog(payload)
        with tempfile.NamedTemporaryFile() as file:
            file.write(bytes(32) + payload)
            file.flush()
            with VerifiedTensorPayloads(catalog, file.name) as reader:
                file.write(b"x")
                file.flush()
                with self.assertRaisesRegex(ValueError, "changed after identity"):
                    reader.read_range("test.weight", 0, 1)

    def test_sample_report_records_raw_bounded_bytes_only(self):
        payload = bytes(range(37))
        catalog = self.payload_catalog(payload)
        with tempfile.NamedTemporaryFile() as file:
            file.write(bytes(32) + payload)
            file.flush()
            result = sample_tensor(catalog, Path(file.name), "test.weight", 19, 6)
        self.assertEqual(result["sample_bytes_read"], 19)
        self.assertEqual(result["max_chunk_bytes"], 6)
        self.assertTrue(result["bytes_returned_unchanged"])
        self.assertFalse(result["payload_decoded"])
        self.assertFalse(result["inference_performed"])

    def test_nonpositive_hash_block_size_rejected(self):
        """VerifiedTensorPayloads rejects a non-positive hash block size."""
        catalog = self.payload_catalog(b"payload")
        with tempfile.NamedTemporaryFile() as file:
            file.write(bytes(32) + b"payload")
            file.flush()
            with self.assertRaisesRegex(ValueError, "hash block size"):
                VerifiedTensorPayloads(catalog, file.name, hash_block_bytes=0)

    def test_read_range_rejects_non_integer_and_negative_arguments(self):
        """read_range rejects non-integer, negative, and zero-length arguments."""
        payload = bytes(range(37))
        catalog = self.payload_catalog(payload)
        with tempfile.NamedTemporaryFile() as file:
            file.write(bytes(32) + payload)
            file.flush()
            with VerifiedTensorPayloads(catalog, file.name) as reader:
                with self.assertRaisesRegex(ValueError, "outside"):
                    reader.read_range("test.weight", -1, 4)
                with self.assertRaisesRegex(ValueError, "outside"):
                    reader.read_range("test.weight", 0, 0)
                with self.assertRaisesRegex(ValueError, "outside"):
                    reader.read_range("test.weight", 1.5, 4)
                with self.assertRaisesRegex(ValueError, "outside"):
                    reader.read_range("test.weight", 0, "4")

    def test_read_range_rejects_unknown_tensor(self):
        """read_range rejects a tensor name absent from the catalog."""
        payload = bytes(range(37))
        catalog = self.payload_catalog(payload)
        with tempfile.NamedTemporaryFile() as file:
            file.write(bytes(32) + payload)
            file.flush()
            with VerifiedTensorPayloads(catalog, file.name) as reader:
                with self.assertRaises(KeyError):
                    reader.read_range("missing.weight", 0, 4)

    def test_iter_chunks_rejects_unknown_tensor(self):
        """iter_chunks rejects a tensor name absent from the catalog."""
        payload = bytes(range(37))
        catalog = self.payload_catalog(payload)
        with tempfile.NamedTemporaryFile() as file:
            file.write(bytes(32) + payload)
            file.flush()
            with VerifiedTensorPayloads(catalog, file.name) as reader:
                with self.assertRaises(KeyError):
                    list(reader.iter_chunks("missing.weight", 8))

    def test_context_manager_closes_reader(self):
        """The context manager closes the underlying file descriptor."""
        payload = bytes(range(37))
        catalog = self.payload_catalog(payload)
        with tempfile.NamedTemporaryFile() as file:
            file.write(bytes(32) + payload)
            file.flush()
            with VerifiedTensorPayloads(catalog, file.name) as reader:
                self.assertGreaterEqual(reader.fileno(), 0)
            with self.assertRaises(ValueError):
                reader.read_range("test.weight", 0, 4)


if __name__ == "__main__":
    unittest.main()
