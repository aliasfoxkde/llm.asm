#!/usr/bin/env python3
"""Behavioral tests for config read, dump, and capability validation."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import os
import sys
import tempfile
from unittest import mock
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from runtime_config_cli import canonical_digest, main, validate_config  # noqa: E402

EVIDENCE = ROOT / "docs/history/evidence"


def load(path: str) -> dict:
    return json.loads((EVIDENCE / path).read_text())


class RuntimeConfigCliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cpu_config = load("2026-12-08-p5-1-runtime-config-cpu.json")
        cls.volta_config = load("2026-12-08-p5-1-runtime-config-volta.json")
        cls.qwen3 = load("2026-12-08-p5-2-model-fingerprint-qwen3.json")
        cls.qwen4 = load("2026-12-08-p4-2-model-fingerprint-qwen4.json")
        cls.fedora = load("2026-12-08-p4-1-hardware-fingerprint-fedora.json")
        cls.t5500 = load("2026-12-08-p4-1-hardware-fingerprint-t5500.json")

    def test_supported_cpu_config_is_eligible_and_explains_selection(self) -> None:
        result = self.evaluate(self.cpu_config, self.fedora, self.qwen3, {})
        self.assertEqual(result["status"], "eligible")
        self.assertEqual(result["selected_backend"], "cpu")
        self.assertIsNone(result["selected_profile"])
        self.assertEqual(result["unsupported_options"], [])
        self.assertIn("AVX2", result["detected_capabilities"]["cpu_isa"])

    def test_volta_config_fails_closed_without_named_physical_gate(self) -> None:
        result = self.evaluate(self.volta_config, self.t5500, self.qwen3, {})
        self.assertEqual(result["status"], "ineligible")
        self.assertIn("physical_safety_gate_not_cleared:p0_7_gpu1_bounded", result["rejection_reasons"])

    def test_volta_capability_passes_only_when_gate_is_explicitly_true(self) -> None:
        result = self.evaluate(self.volta_config, self.t5500, self.qwen3, {"p0_7_gpu1_bounded": True})
        self.assertEqual(result["status"], "eligible")
        self.assertEqual(result["selected_device_uuid"], self.volta_config["selection"]["device_uuid"])

    def test_cuda_configuration_rejects_unfiltered_device_visibility(self) -> None:
        artifacts = self.qwen3["model"]["weights"]
        result = validate_config(
            self.volta_config,
            self.t5500,
            self.qwen3,
            {"p0_7_gpu1_bounded": True},
            artifacts[0]["sha256"],
            None,
        )
        self.assertIn("cuda_visible_devices_must_contain_only_selected_uuid", result["rejection_reasons"])

    def test_qwen4_is_rejected_by_current_qwen3_runtime_contract(self) -> None:
        config = copy.deepcopy(self.cpu_config)
        config["model"]["sha256"] = self.qwen4["model"]["weights"][0]["sha256"]
        result = self.evaluate(config, self.fedora, self.qwen4, {})
        self.assertEqual(result["status"], "ineligible")
        self.assertIn("model_architecture_not_supported_by_current_runtime", result["rejection_reasons"])

    def test_hash_mismatch_and_unvalidated_backend_are_reported(self) -> None:
        config = copy.deepcopy(self.volta_config)
        config["model"]["sha256"] = "a" * 64
        result = self.evaluate(config, self.t5500, self.qwen3, {"p0_7_gpu1_bounded": True})
        self.assertIn("model_sha256_does_not_match_fingerprint", result["rejection_reasons"])
        rtx = copy.deepcopy(config)
        rtx["model"]["sha256"] = self.qwen3["model"]["weights"][0]["sha256"]
        rtx["selection"] = {"backend": "cuda-sm80", "device_uuid": self.fedora["hardware"]["gpus"][0]["uuid"]}
        result = self.evaluate(rtx, self.fedora, self.qwen3, {"p0_10_rtx_runtime": True})
        self.assertIn("backend_not_validated:cuda", result["rejection_reasons"])

    def test_tampered_hardware_or_model_fingerprint_fails_closed(self) -> None:
        changed_hardware = copy.deepcopy(self.fedora)
        changed_hardware["hardware"]["memory_bytes"] += 1
        result = self.evaluate(self.cpu_config, changed_hardware, self.qwen3, {})
        self.assertEqual(result["status"], "invalid")
        self.assertIn("hardware_fingerprint_digest_mismatch", result["rejection_reasons"])
        changed_model = copy.deepcopy(self.qwen3)
        changed_model["model"]["weights"][0]["quantization"] = "Q4_0"
        result = self.evaluate(self.cpu_config, self.fedora, changed_model, {})
        self.assertEqual(result["status"], "invalid")
        self.assertIn("model_fingerprint_digest_mismatch", result["rejection_reasons"])

    def test_unknown_option_is_named_in_dump_and_validation(self) -> None:
        config = copy.deepcopy(self.cpu_config)
        config["runtime"]["streams"] = 4
        errors = io.StringIO()
        path = self.write_temp_config(config)
        try:
            with contextlib.redirect_stdout(errors):
                code = main(["dump", "--config", str(path)])
        finally:
            path.unlink()
        result = json.loads(errors.getvalue())
        self.assertEqual(code, 2)
        self.assertEqual(result["unsupported_options"], ["runtime.streams"])

    def test_dump_command_has_stable_valid_shape(self) -> None:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(["dump", "--config", str(EVIDENCE / "2026-12-08-p5-1-runtime-config-cpu.json")])
        result = json.loads(output.getvalue())
        self.assertEqual(code, 0)
        self.assertTrue(result["valid"])
        self.assertEqual(result["schema_version"], 1)

    def test_validate_command_requires_and_verifies_model_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = copy.deepcopy(self.cpu_config)
            config["model"]["path"] = str(root / "deliberately-missing.asmbin")
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config))
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = main([
                    "validate", "--config", str(config_path),
                    "--hardware", str(EVIDENCE / "2026-12-08-p4-1-hardware-fingerprint-fedora.json"),
                    "--model-fingerprint", str(EVIDENCE / "2026-12-08-p5-2-model-fingerprint-qwen3.json"),
                ])
        result = json.loads(output.getvalue())
        self.assertEqual(code, 2)
        self.assertEqual(result["status"], "ineligible")
        self.assertIn("model_file_not_found_or_unreadable", result["rejection_reasons"])

    def test_validate_command_accepts_matching_local_artifact_hash(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifact = root / "fixture.asmbin"
            artifact.write_bytes(b"deterministic model identity fixture")
            artifact_hash = hashlib.sha256(artifact.read_bytes()).hexdigest()
            config = copy.deepcopy(self.cpu_config)
            config["model"] = {"path": str(artifact), "sha256": artifact_hash}
            model = copy.deepcopy(self.qwen3)
            model["model"]["weights"][0]["sha256"] = artifact_hash
            model_hash = canonical_digest(model["model"])
            model["fingerprints"]["model_sha256"] = model_hash
            model["fingerprints"]["runtime_contract_sha256"] = canonical_digest({"model_sha256": model_hash, "runtime_contract": model["runtime_contract"]})
            config_path = root / "config.json"
            model_path = root / "model-fingerprint.json"
            config_path.write_text(json.dumps(config))
            model_path.write_text(json.dumps(model))
            output = io.StringIO()
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}), contextlib.redirect_stdout(output):
                code = main([
                    "validate", "--config", str(config_path),
                    "--hardware", str(EVIDENCE / "2026-12-08-p4-1-hardware-fingerprint-fedora.json"),
                    "--model-fingerprint", str(model_path),
                ])
            result = json.loads(output.getvalue())
            self.assertEqual(code, 0)
            self.assertEqual(result["status"], "eligible")
            self.assertTrue(result["model_file_verified"])

    def evaluate(self, config: dict, hardware: dict, model: dict, gates: dict) -> dict:
        artifacts = model.get("model", {}).get("weights", [])
        verified_hash = artifacts[0].get("sha256") if artifacts else None
        visible = [config["selection"]["device_uuid"]] if config["selection"]["backend"] != "cpu" else None
        return validate_config(config, hardware, model, gates, verified_hash, visible)

    @staticmethod
    def write_temp_config(config: dict) -> Path:
        import tempfile

        handle = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
        with handle:
            json.dump(config, handle)
        return Path(handle.name)


if __name__ == "__main__":
    unittest.main()
