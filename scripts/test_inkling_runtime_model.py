#!/usr/bin/env python3
"""Deterministic tests for the runtime-owned Inkling model object."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from inkling_runtime_model import InklingRuntimeModel, RequiredTensorRole
from inkling_tensor_views import InklingTensorCatalog


def fixture_catalog() -> InklingTensorCatalog:
    """Build a minimal catalog fixture for testing."""
    # Create a catalog with the correct tensor count (704) to pass validation
    manifest = {
        "base_model": {
            "revision": "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
            "architecture": "inkling2_loop",
            "config": {
                "layers": 4,
                "loop_start_layer": 1,
                "loop_end_layer": 3,
                "loop_passes": 2,
            },
        },
        "gguf_candidates": [
            {
                "file": "test.gguf",
                "bytes": 24576,
                "sha256": "a" * 64,
                "repository": "test/repo",
                "revision": "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
            }
        ],
    }
    # Create 704 tensors to match the expected count
    tensors = []
    for i in range(704):
        tensors.append(
            {
                "name": f"tensor_{i}",
                "shape": [8],
                "dimensions": 1,
                "type_id": 0,
                "type_name": "F32",
                "offset": 1024 + i * 32,
                "data_offset_relative": i * 32,
                "byte_size": 32,
                "alignment": 32,
            }
        )
    inventory = {
        "file": "test.gguf",
        "file_size": 24576,
        "tensor_count": 704,
        "architecture": "inkling2_loop",
        "data_offset": 1024,
        "metadata": {},
        "tensors": tensors,
    }
    sidecar_tensors = []
    for i in range(704):
        sidecar_tensors.append(
            {
                "source_name": f"tensor_{i}",
                "shape": [8],
                "rank": 1,
                "ggml_type_id": 0,
                "ggml_type_name": "F32",
                "source_offset": 1024 + i * 32,
                "data_offset_relative": i * 32,
                "byte_size": 32,
                "alignment": 32,
                "runtime_supported": False,
            }
        )
    sidecar = {
        "format": "llm.asm.inkling-sidecar",
        "version": 1,
        "source": {
            "repository": "test/repo",
            "revision": "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
            "file": "test.gguf",
            "sha256": "a" * 64,
            "file_size": 24576,
            "gguf_version": 3,
            "data_offset": 1024,
            "inventory_sha256": "30a32f0c1dba89ec8def19c18de167cfaf08bc16a8a7e18b19460750b74ade39",
        },
        "architecture": {
            "name": "inkling2_loop",
            "model_revision": "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
            "metadata_sha256": "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
            "physical_layer_count": 4,
            "loop_start": 1,
            "loop_end_exclusive": 3,
            "loop_passes": 2,
        },
        "execution": {
            "executable": False,
            "payload_transformed": False,
            "runtime_family_status": "unsupported",
        },
        "unsupported_features": [
            "loop execution",
            "recurrent state",
            "attention",
            "MoE",
            "tokenizer execution",
            "adapter application",
            "quantized tensor decoding",
        ],
        "tensors": sidecar_tensors,
    }
    role_mappings = []
    for i in range(704):
        role_mappings.append(
            {
                "name": f"tensor_{i}",
                "source_role": f"role_{i}",
                "shape": [8],
                "dimensions": 1,
                "type_id": 0,
                "type_name": "F32",
                "offset": 1024 + i * 32,
                "data_offset_relative": i * 32,
                "byte_size": 32,
                "runtime_supported": False,
            }
        )
    role_map = {
        "schema": "llm.asm.inkling-tensor-role-map",
        "architecture": "inkling2_loop",
        "source_tensor_count": 704,
        "source_inventory": "2026-12-04-t5500-inkling-iq3s-runtime-tensors.json",
        "source_inventory_sha256": "30a32f0c1dba89ec8def19c18de167cfaf08bc16a8a7e18b19460750b74ade39",
        "runtime_executable": False,
        "mappings": role_mappings,
    }
    return InklingTensorCatalog.from_evidence(manifest, inventory, sidecar, role_map)


class InklingRuntimeModelTest(unittest.TestCase):
    def test_valid_required_roles_pass(self) -> None:
        catalog = fixture_catalog()
        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as f:
            f.write(b"\x00" * 24576)
            path = Path(f.name)

        try:
            required = [
                RequiredTensorRole("tensor_0", "role_0", 32),
                RequiredTensorRole("tensor_1", "role_1", 32),
            ]
            with patch("inkling_runtime_model.VerifiedTensorPayloads") as mock_payloads:
                mock_payloads.return_value = Mock()
                model = InklingRuntimeModel.open(catalog, path, required)
                self.assertTrue(model._validated)
                model.close()
        finally:
            path.unlink()

    def test_unknown_required_tensor_rejects(self) -> None:
        catalog = fixture_catalog()
        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as f:
            f.write(b"\x00" * 24576)
            path = Path(f.name)

        try:
            required = [RequiredTensorRole("unknown_tensor", "role", 32)]
            with patch("inkling_runtime_model.VerifiedTensorPayloads") as mock_payloads:
                mock_payloads.return_value = Mock()
                with self.assertRaisesRegex(ValueError, "unknown required tensor"):
                    InklingRuntimeModel.open(catalog, path, required)
        finally:
            path.unlink()

    def test_duplicate_required_role_rejects(self) -> None:
        catalog = fixture_catalog()
        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as f:
            f.write(b"\x00" * 24576)
            path = Path(f.name)

        try:
            required = [
                RequiredTensorRole("tensor_0", "role_0", 32),
                RequiredTensorRole("tensor_0", "role_0", 32),
            ]
            with patch("inkling_runtime_model.VerifiedTensorPayloads") as mock_payloads:
                mock_payloads.return_value = Mock()
                with self.assertRaisesRegex(ValueError, "duplicate required tensor role"):
                    InklingRuntimeModel.open(catalog, path, required)
        finally:
            path.unlink()

    def test_insufficient_tensor_size_rejects(self) -> None:
        catalog = fixture_catalog()
        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as f:
            f.write(b"\x00" * 24576)
            path = Path(f.name)

        try:
            required = [RequiredTensorRole("tensor_0", "role_0", 64)]
            with patch("inkling_runtime_model.VerifiedTensorPayloads") as mock_payloads:
                mock_payloads.return_value = Mock()
                with self.assertRaisesRegex(ValueError, "minimum required is 64"):
                    InklingRuntimeModel.open(catalog, path, required)
        finally:
            path.unlink()

    def test_role_mismatch_rejects(self) -> None:
        catalog = fixture_catalog()
        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as f:
            f.write(b"\x00" * 24576)
            path = Path(f.name)

        try:
            required = [RequiredTensorRole("tensor_0", "wrong_role", 32)]
            with patch("inkling_runtime_model.VerifiedTensorPayloads") as mock_payloads:
                mock_payloads.return_value = Mock()
                with self.assertRaisesRegex(ValueError, "has role role_0, expected wrong_role"):
                    InklingRuntimeModel.open(catalog, path, required)
        finally:
            path.unlink()

    def test_closed_model_rejects_reads(self) -> None:
        catalog = fixture_catalog()
        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as f:
            f.write(b"\x00" * 24576)
            path = Path(f.name)

        try:
            required = [RequiredTensorRole("tensor_0", "role_0", 32)]
            with patch("inkling_runtime_model.VerifiedTensorPayloads") as mock_payloads:
                mock_payloads.return_value = Mock()
                model = InklingRuntimeModel.open(catalog, path, required)
                model.close()
                with self.assertRaisesRegex(ValueError, "model is closed"):
                    model.read_tensor("tensor_0")
        finally:
            path.unlink()

    def test_context_manager_closes_model(self) -> None:
        catalog = fixture_catalog()
        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as f:
            f.write(b"\x00" * 24576)
            path = Path(f.name)

        try:
            required = [RequiredTensorRole("tensor_0", "role_0", 32)]
            with patch("inkling_runtime_model.VerifiedTensorPayloads") as mock_payloads:
                mock_payloads.return_value = Mock()
                with InklingRuntimeModel.open(catalog, path, required) as model:
                    self.assertTrue(model._validated)
                self.assertTrue(model._closed)
        finally:
            path.unlink()


if __name__ == "__main__":
    unittest.main()
