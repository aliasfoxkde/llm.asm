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
from runtime_config_cli import canonical_digest, combine_calibrations, main, recommend_profile, validate_config  # noqa: E402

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
        cls.current_t5500 = json.loads((EVIDENCE / "2026-12-08-p2-13h-t5500-current-source/hardware-fingerprint-current-source.json").read_text())
        cls.calibration = json.loads((EVIDENCE / "2026-12-08-p4-4-first-run-calibration-t5500/final/calibration.json").read_text())

    def test_automatic_recommendation_replays_validated_measured_profiles(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            inputs = self.recommendation_inputs(Path(temporary))
            inputs["physical_gates"] = {"p0_7_gpu1_bounded": True}
            inputs["visible_gpu_uuids"] = [self.volta_config["selection"]["device_uuid"]]
            result = recommend_profile(**inputs)
            replay = recommend_profile(**inputs)
        self.assertEqual(result, replay)
        self.assertEqual(result["status"], "selected")
        self.assertEqual(result["mode"], "automatic")
        self.assertEqual(result["selected_profile"]["backend"], "cuda-volta")
        self.assertEqual(result["selected_profile"]["device_uuid"], self.volta_config["selection"]["device_uuid"])
        self.assertTrue(result["selected_profile"]["token_parity_verified"])
        self.assertEqual(result["application"], "not_applied")
        try:
            from jsonschema import Draft202012Validator, FormatChecker
        except ImportError:
            return
        schema = json.loads((ROOT / "docs/formats/automatic-recommendation-v1.schema.json").read_text())
        Draft202012Validator.check_schema(schema)
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(result)

    def test_automatic_recommendation_defaults_to_cpu_without_visible_gpu(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            inputs = self.recommendation_inputs(Path(temporary))
            inputs["physical_gates"] = {"p0_7_gpu1_bounded": True}
            result = recommend_profile(**inputs)
        self.assertEqual(result["selected_profile"]["backend"], "cpu")
        self.assertEqual(result["selected_profile"]["threads"], 5)
        gpu_candidate = next(item for item in result["rejected_candidates"] if item["backend"] == "cuda-volta")
        self.assertIn("cuda_visible_devices_must_contain_only_selected_uuid", gpu_candidate["rejection_reasons"])
        self.assertIsNone(result["selected_profile"]["cpu_affinity"])
        self.assertEqual(result["selected_profile"]["threads"], 5)
        pinned = [item for item in result["rejected_candidates"] if item["backend"] == "cpu"]
        self.assertTrue(any("cpu_affinity_not_representable_in_runtime_config" in item["rejection_reasons"] for item in pinned))

    def test_automatic_recommendation_combines_matching_captures(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            inputs = self.recommendation_inputs(Path(temporary))
            cpu_sweep = json.loads((EVIDENCE / "2026-12-08-p4-5a-t5500-cpu/finalists/calibration.json").read_text())
            cpu_sweep["model_file_sha256"] = inputs["verified_model_sha256"]
            cpu_sweep["model_fingerprint_sha256"] = inputs["model_doc"]["fingerprints"]["model_sha256"]
            cpu_sweep["cpu_binary_sha256"] = inputs["cpu_binary_sha256"]
            for candidate in cpu_sweep["candidates"]:
                candidate["preflight"]["model_sha256"] = inputs["verified_model_sha256"]
            calibrations = [inputs["calibration"], cpu_sweep]
            hashes = [canonical_digest(value) for value in calibrations]
            combined, combined_hash = combine_calibrations(calibrations, hashes)
            inputs["calibration"] = combined
            inputs["calibration_sha256"] = combined_hash
            result = recommend_profile(**inputs)
        self.assertEqual(result["selected_profile"]["backend"], "cpu")
        self.assertEqual(result["selected_profile"]["threads"], 5)
        self.assertIsNone(result["selected_profile"]["cpu_affinity"])

    def test_automatic_recommendation_rejects_mismatched_calibration_workloads(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            inputs = self.recommendation_inputs(Path(temporary))
            other = copy.deepcopy(inputs["calibration"])
            other["probe"]["max_new_tokens"] += 1
            with self.assertRaisesRegex(ValueError, "calibration_probe_mismatch_across_inputs"):
                combine_calibrations([inputs["calibration"], other], ["a" * 64, "b" * 64])

    def test_automatic_recommendation_rejects_gpu_without_physical_gate(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            inputs = self.recommendation_inputs(Path(temporary))
            inputs["visible_gpu_uuids"] = [self.volta_config["selection"]["device_uuid"]]
            result = recommend_profile(**inputs)
        self.assertEqual(result["selected_profile"]["backend"], "cpu")
        gpu_candidate = next(item for item in result["rejected_candidates"] if item["backend"] == "cuda-volta")
        self.assertIn(
            "physical_safety_gate_not_cleared:p0_7_gpu1_bounded",
            gpu_candidate["rejection_reasons"],
        )

    def test_automatic_recommendation_rejects_candidate_with_output_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            inputs = self.recommendation_inputs(Path(temporary))
            inputs["physical_gates"] = {"p0_7_gpu1_bounded": True}
            inputs["visible_gpu_uuids"] = [self.volta_config["selection"]["device_uuid"]]
            gpu_candidate = next(candidate for candidate in inputs["calibration"]["candidates"] if candidate.get("backend") == "cuda-volta")
            gpu_candidate["runs"][0]["generated_token_ids"][0] += 1
            result = recommend_profile(**inputs)
        self.assertEqual(result["selected_profile"]["backend"], "cpu")
        gpu_candidate = next(item for item in result["rejected_candidates"] if item["backend"] == "cuda-volta")
        self.assertIn("measurement_output_inconsistent", gpu_candidate["rejection_reasons"])

    def test_automatic_recommendation_rejects_stale_hardware_and_binary(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            inputs = self.recommendation_inputs(Path(temporary))
            inputs["calibration"]["hardware_sha256"] = "0" * 64
            result = recommend_profile(**inputs)
            self.assertEqual(result["status"], "no_eligible_candidates")
            self.assertIn("calibration_hardware_fingerprint_mismatch", result["rejected_candidates"][0]["rejection_reasons"])

            inputs = self.recommendation_inputs(Path(temporary))
            inputs["cpu_binary_sha256"] = "0" * 64
            result = recommend_profile(**inputs)
        self.assertEqual(result["status"], "no_eligible_candidates")
        self.assertIn("cpu_binary_sha256_mismatch", result["rejected_candidates"][0]["rejection_reasons"])

    def test_recommend_command_emits_offline_suggestion_without_applying_it(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs = self.recommendation_inputs(root)
            paths = {
                "config": root / "config.json",
                "hardware": root / "hardware.json",
                "model": root / "model.json",
                "calibration": root / "calibration.json",
                "gates": root / "gates.json",
            }
            for name, value in (
                ("config", inputs["config"]),
                ("hardware", inputs["hardware_doc"]),
                ("model", inputs["model_doc"]),
                ("calibration", inputs["calibration"]),
                ("gates", {"p0_7_gpu1_bounded": True}),
            ):
                paths[name].write_text(json.dumps(value))
            output = io.StringIO()
            with mock.patch.dict(os.environ, {}, clear=True), contextlib.redirect_stdout(output):
                code = main([
                    "recommend", "--config", str(paths["config"]),
                    "--hardware", str(paths["hardware"]),
                    "--model-fingerprint", str(paths["model"]),
                    "--calibration", str(paths["calibration"]),
                    "--cpu-binary", str(root / "asm-llm-safe"),
                    "--gpu-binary", str(root / "asm-llm-gpu-volta"),
                    "--physical-gates", str(paths["gates"]),
                    "--visible-gpu-uuid", self.volta_config["selection"]["device_uuid"],
                ])
        result = json.loads(output.getvalue())
        self.assertEqual(code, 0)
        self.assertEqual(result["status"], "selected")
        self.assertEqual(result["mode"], "automatic")
        self.assertEqual(result["suggested_config"]["policy"]["mode"], "manual")
        self.assertEqual(result["application"], "not_applied")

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

    def recommendation_inputs(self, directory: Path) -> dict:
        model_file = directory / "qwen3-fixture.asmbin"
        cpu_binary = directory / "asm-llm-safe"
        gpu_binary = directory / "asm-llm-gpu-volta"
        model_file.write_bytes(b"deterministic automatic recommendation model")
        cpu_binary.write_bytes(b"deterministic cpu runtime")
        gpu_binary.write_bytes(b"deterministic gpu runtime")
        model_sha = hashlib.sha256(model_file.read_bytes()).hexdigest()
        cpu_sha = hashlib.sha256(cpu_binary.read_bytes()).hexdigest()
        gpu_sha = hashlib.sha256(gpu_binary.read_bytes()).hexdigest()

        model = copy.deepcopy(self.qwen3)
        model["model"]["weights"][0]["sha256"] = model_sha
        model_hash = canonical_digest(model["model"])
        model["fingerprints"]["model_sha256"] = model_hash
        model["fingerprints"]["runtime_contract_sha256"] = canonical_digest({
            "model_sha256": model_hash,
            "runtime_contract": model["runtime_contract"],
        })
        config = copy.deepcopy(self.cpu_config)
        config["model"] = {"path": str(model_file), "sha256": model_sha}
        config["runtime"].update({"context_tokens": 256, "max_new_tokens": 8})
        config["sampling"]["temperature"] = 0

        calibration = copy.deepcopy(self.calibration)
        calibration["model_file_sha256"] = model_sha
        calibration["model_fingerprint_sha256"] = model_hash
        calibration["cpu_binary_sha256"] = cpu_sha
        calibration["gpu_binary_sha256"] = gpu_sha
        for candidate in calibration["candidates"]:
            candidate["preflight"]["model_sha256"] = model_sha
            candidate["preflight"]["model_file_verified"] = True
        unpinned = json.loads((EVIDENCE / "2026-12-08-p4-5a-t5500-cpu/affinity/calibration.json").read_text())
        unpinned["model_file_sha256"] = model_sha
        unpinned["model_fingerprint_sha256"] = model_hash
        unpinned["cpu_binary_sha256"] = cpu_sha
        for candidate in unpinned["candidates"]:
            candidate["preflight"]["model_sha256"] = model_sha
            candidate["preflight"]["model_file_verified"] = True
        source_calibrations = [calibration, unpinned]
        source_hashes = [canonical_digest(value) for value in source_calibrations]
        calibration, calibration_sha = combine_calibrations(source_calibrations, source_hashes)
        return {
            "config": config,
            "calibration": calibration,
            "hardware_doc": copy.deepcopy(self.current_t5500),
            "model_doc": model,
            "physical_gates": {},
            "verified_model_sha256": model_sha,
            "cpu_binary_sha256": cpu_sha,
            "gpu_binary_sha256": gpu_sha,
            "visible_gpu_uuids": None,
            "calibration_sha256": calibration_sha,
        }

    @staticmethod
    def write_temp_config(config: dict) -> Path:
        import tempfile

        handle = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
        with handle:
            json.dump(config, handle)
        return Path(handle.name)


if __name__ == "__main__":
    unittest.main()
