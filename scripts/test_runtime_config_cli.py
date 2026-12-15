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
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from runtime_config_cli import (  # noqa: E402
    canonical_digest,
    combine_calibrations,
    custom_profile,
    main,
    optimal_profile,
    recommend_profile,
    validate_config,
)

EVIDENCE = ROOT / "docs/history/evidence"


def load(path: str) -> dict:
    return json.loads((EVIDENCE / path).read_text())  # type: ignore[no-any-return]


class RuntimeConfigCliTests(unittest.TestCase):
    calibration: Any
    cpu_config: dict[str, Any]
    current_t5500: Any
    fedora: dict[str, Any]
    qwen3: dict[str, Any]
    qwen4: dict[str, Any]
    t5500: dict[str, Any]
    volta_config: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls.cpu_config = load("2026-12-08-p5-1-runtime-config-cpu.json")
        cls.volta_config = load("2026-12-08-p5-1-runtime-config-volta.json")
        cls.qwen3 = load("2026-12-08-p5-2-model-fingerprint-qwen3.json")
        cls.qwen4 = load("2026-12-08-p4-2-model-fingerprint-qwen4.json")
        cls.fedora = load("2026-12-08-p4-1-hardware-fingerprint-fedora.json")
        cls.t5500 = load("2026-12-08-p4-1-hardware-fingerprint-t5500.json")
        cls.current_t5500 = json.loads(
            (
                EVIDENCE
                / "2026-12-08-p2-13h-t5500-current-source/hardware-fingerprint-current-source.json"
            ).read_text()
        )
        cls.calibration = json.loads(
            (
                EVIDENCE / "2026-12-08-p4-4-first-run-calibration-t5500/final/calibration.json"
            ).read_text()
        )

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
        self.assertEqual(
            result["selected_profile"]["device_uuid"], self.volta_config["selection"]["device_uuid"]
        )
        self.assertTrue(result["selected_profile"]["token_parity_verified"])
        self.assertEqual(result["application"], "not_applied")
        try:
            from jsonschema import Draft202012Validator, FormatChecker
        except ImportError:
            return
        schema = json.loads(
            (ROOT / "docs/formats/automatic-recommendation-v1.schema.json").read_text()
        )
        Draft202012Validator.check_schema(schema)
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(result)

    def test_automatic_recommendation_defaults_to_cpu_without_visible_gpu(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            inputs = self.recommendation_inputs(Path(temporary))
            inputs["physical_gates"] = {"p0_7_gpu1_bounded": True}
            result = recommend_profile(**inputs)
        self.assertEqual(result["selected_profile"]["backend"], "cpu")
        self.assertEqual(result["selected_profile"]["threads"], 5)
        gpu_candidate = next(
            item for item in result["rejected_candidates"] if item["backend"] == "cuda-volta"
        )
        self.assertIn(
            "cuda_visible_devices_must_contain_only_selected_uuid",
            gpu_candidate["rejection_reasons"],
        )
        self.assertIsNone(result["selected_profile"]["cpu_affinity"])
        self.assertEqual(result["selected_profile"]["threads"], 5)
        pinned = [item for item in result["rejected_candidates"] if item["backend"] == "cpu"]
        self.assertTrue(
            any(
                "cpu_affinity_not_representable_in_runtime_config" in item["rejection_reasons"]
                for item in pinned
            )
        )

    def test_automatic_recommendation_combines_matching_captures(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            inputs = self.recommendation_inputs(Path(temporary))
            cpu_sweep = json.loads(
                (EVIDENCE / "2026-12-08-p4-5a-t5500-cpu/finalists/calibration.json").read_text()
            )
            cpu_sweep["model_file_sha256"] = inputs["verified_model_sha256"]
            cpu_sweep["model_fingerprint_sha256"] = inputs["model_doc"]["fingerprints"][
                "model_sha256"
            ]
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
        gpu_candidate = next(
            item for item in result["rejected_candidates"] if item["backend"] == "cuda-volta"
        )
        self.assertIn(
            "physical_safety_gate_not_cleared:p0_7_gpu1_bounded",
            gpu_candidate["rejection_reasons"],
        )

    def test_automatic_recommendation_rejects_candidate_with_output_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            inputs = self.recommendation_inputs(Path(temporary))
            inputs["physical_gates"] = {"p0_7_gpu1_bounded": True}
            inputs["visible_gpu_uuids"] = [self.volta_config["selection"]["device_uuid"]]
            gpu_candidate = next(
                candidate
                for candidate in inputs["calibration"]["candidates"]
                if candidate.get("backend") == "cuda-volta"
            )
            gpu_candidate["runs"][0]["generated_token_ids"][0] += 1
            result = recommend_profile(**inputs)
        self.assertEqual(result["selected_profile"]["backend"], "cpu")
        gpu_candidate = next(
            item for item in result["rejected_candidates"] if item["backend"] == "cuda-volta"
        )
        self.assertIn("measurement_output_inconsistent", gpu_candidate["rejection_reasons"])

    def test_automatic_recommendation_rejects_stale_hardware_and_binary(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            inputs = self.recommendation_inputs(Path(temporary))
            inputs["calibration"]["hardware_sha256"] = "0" * 64
            result = recommend_profile(**inputs)
            self.assertEqual(result["status"], "no_eligible_candidates")
            self.assertIn(
                "calibration_hardware_fingerprint_mismatch",
                result["rejected_candidates"][0]["rejection_reasons"],
            )

            inputs = self.recommendation_inputs(Path(temporary))
            inputs["cpu_binary_sha256"] = "0" * 64
            result = recommend_profile(**inputs)
        self.assertEqual(result["status"], "no_eligible_candidates")
        self.assertIn(
            "cpu_binary_sha256_mismatch", result["rejected_candidates"][0]["rejection_reasons"]
        )

    def test_optimal_profile_selects_from_balanced_pareto_frontier_and_applies_constraints(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            inputs = self.recommendation_inputs(Path(temporary))
            inputs["physical_gates"] = {"p0_7_gpu1_bounded": True}
            inputs["visible_gpu_uuids"] = [self.volta_config["selection"]["device_uuid"]]
            result = optimal_profile(**inputs)
            replay = optimal_profile(**inputs)
            cpu_only = optimal_profile(**inputs, max_threads=5, allowed_backends=["cpu"])
            no_match = optimal_profile(**inputs, allowed_backends=["cuda-sm80"])
        self.assertEqual(result["schema"], "llm.asm.optimal-recommendation-v1")
        self.assertEqual(result, replay)
        self.assertEqual(result["status"], "selected")
        self.assertTrue(result["pareto_frontier"])
        coordinates = [
            (item["prefill_median"], item["decode_median"]) for item in result["pareto_frontier"]
        ]
        self.assertEqual(len(coordinates), len(set(coordinates)))
        for candidate in result["pareto_frontier"]:
            self.assertFalse(
                any(
                    other is not candidate
                    and other["prefill_median"] >= candidate["prefill_median"]
                    and other["decode_median"] >= candidate["decode_median"]
                    and (
                        other["prefill_median"] > candidate["prefill_median"]
                        or other["decode_median"] > candidate["decode_median"]
                    )
                    for other in result["pareto_frontier"]
                )
            )
        self.assertEqual(
            result["selected_profile"]["balanced_score"],
            max(item["balanced_score"] for item in result["pareto_frontier"]),
        )
        self.assertEqual(result["application"], "not_applied")
        try:
            from jsonschema import Draft202012Validator, FormatChecker
        except ImportError:
            pass
        else:
            schema = json.loads(
                (ROOT / "docs/formats/optimal-recommendation-v1.schema.json").read_text()
            )
            Draft202012Validator.check_schema(schema)
            Draft202012Validator(schema, format_checker=FormatChecker()).validate(result)
        self.assertEqual(cpu_only["selected_profile"]["backend"], "cpu")
        self.assertLessEqual(cpu_only["selected_profile"]["threads"], 5)
        self.assertTrue(
            any(
                "backend_not_allowed" in item["rejection_reasons"]
                for item in cpu_only["rejected_candidates"]
            )
        )
        self.assertEqual(no_match["status"], "no_eligible_candidates")
        self.assertEqual(no_match["pareto_frontier"], [])
        self.assertIsNone(no_match["suggested_config"])

    def test_custom_profile_maps_speed_only_to_measured_pareto_selector(self) -> None:
        weights = {"speed": 1.0, "intelligence_quality": 0.0, "concurrency": 0.0, "latency": 0.0}
        with tempfile.TemporaryDirectory() as temporary:
            inputs = self.recommendation_inputs(Path(temporary))
            inputs["physical_gates"] = {"p0_7_gpu1_bounded": True}
            inputs["visible_gpu_uuids"] = [self.volta_config["selection"]["device_uuid"]]
            result = custom_profile(**inputs, weights=weights)
        self.assertEqual(result["status"], "selected")
        self.assertEqual(result["selected_profile"]["backend"], "cuda-volta")
        self.assertEqual(result["preference_weights"], weights)
        self.assertEqual(result["weighted_objectives"], ["speed"])
        self.assertEqual(result["unmeasured_weighted_objectives"], [])
        self.assertEqual(result["application"], "not_applied")
        try:
            from jsonschema import Draft202012Validator, FormatChecker
        except ImportError:
            pass
        else:
            schema = json.loads(
                (ROOT / "docs/formats/custom-recommendation-v1.schema.json").read_text()
            )
            Draft202012Validator.check_schema(schema)
            Draft202012Validator(schema, format_checker=FormatChecker()).validate(result)

    def test_custom_profile_fails_closed_for_unmeasured_weighted_objectives(self) -> None:
        weights = {"speed": 0.5, "intelligence_quality": 0.2, "concurrency": 0.2, "latency": 0.1}
        with tempfile.TemporaryDirectory() as temporary:
            inputs = self.recommendation_inputs(Path(temporary))
            result = custom_profile(**inputs, weights=weights)
        self.assertEqual(result["status"], "needs_measurements")
        self.assertIsNone(result["selected_profile"])
        self.assertIsNone(result["suggested_config"])
        self.assertEqual(
            result["unmeasured_weighted_objectives"],
            ["intelligence_quality", "concurrency", "latency"],
        )
        self.assertIn("parity", result["metric_availability"]["intelligence_quality"])
        try:
            from jsonschema import Draft202012Validator, FormatChecker
        except ImportError:
            pass
        else:
            schema = json.loads(
                (ROOT / "docs/formats/custom-recommendation-v1.schema.json").read_text()
            )
            Draft202012Validator.check_schema(schema)
            Draft202012Validator(schema, format_checker=FormatChecker()).validate(result)

    def test_custom_profile_rejects_invalid_weight_vectors(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            inputs = self.recommendation_inputs(Path(temporary))
            for weights in (
                {"speed": 1.0},
                {"speed": 0.9, "intelligence_quality": 0.1, "concurrency": 0.0, "latency": 0.1},
                {"speed": -0.1, "intelligence_quality": 0.5, "concurrency": 0.3, "latency": 0.3},
                {"speed": True, "intelligence_quality": 0.0, "concurrency": 0.0, "latency": 0.0},
            ):
                with (
                    self.subTest(weights=weights),
                    self.assertRaisesRegex(ValueError, "custom_weights_invalid"),
                ):
                    custom_profile(**inputs, weights=weights)

    def test_optimal_profile_rejects_invalid_constraints(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            inputs = self.recommendation_inputs(Path(temporary))
            with self.assertRaisesRegex(ValueError, "max_threads_must_be_in_range_1_256"):
                optimal_profile(**inputs, max_threads=0)
            with self.assertRaisesRegex(ValueError, "max_threads_must_be_in_range_1_256"):
                optimal_profile(**inputs, max_threads=257)
            with self.assertRaisesRegex(ValueError, "allowed_backends_invalid"):
                optimal_profile(**inputs, allowed_backends=["cuda-unverified"])

    def test_custom_command_accepts_weight_flags_and_returns_offline_selection(self) -> None:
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
                code = main(
                    [
                        "custom",
                        "--config",
                        str(paths["config"]),
                        "--hardware",
                        str(paths["hardware"]),
                        "--model-fingerprint",
                        str(paths["model"]),
                        "--calibration",
                        str(paths["calibration"]),
                        "--cpu-binary",
                        str(root / "asm-llm-safe"),
                        "--gpu-binary",
                        str(root / "asm-llm-gpu-volta"),
                        "--physical-gates",
                        str(paths["gates"]),
                        "--visible-gpu-uuid",
                        self.volta_config["selection"]["device_uuid"],
                        "--weight-speed",
                        "1",
                        "--weight-intelligence-quality",
                        "0",
                        "--weight-concurrency",
                        "0",
                        "--weight-latency",
                        "0",
                    ]
                )
        result = json.loads(output.getvalue())
        self.assertEqual(code, 0)
        self.assertEqual(result["mode"], "custom")
        self.assertEqual(result["selected_profile"]["backend"], "cuda-volta")
        self.assertEqual(result["preference_weights"]["speed"], 1.0)
        self.assertEqual(result["application"], "not_applied")

    def test_optimal_command_emits_constrained_pareto_result(self) -> None:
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
                code = main(
                    [
                        "optimal",
                        "--config",
                        str(paths["config"]),
                        "--hardware",
                        str(paths["hardware"]),
                        "--model-fingerprint",
                        str(paths["model"]),
                        "--calibration",
                        str(paths["calibration"]),
                        "--cpu-binary",
                        str(root / "asm-llm-safe"),
                        "--gpu-binary",
                        str(root / "asm-llm-gpu-volta"),
                        "--physical-gates",
                        str(paths["gates"]),
                        "--visible-gpu-uuid",
                        self.volta_config["selection"]["device_uuid"],
                        "--allowed-backend",
                        "cpu",
                        "--max-threads",
                        "5",
                    ]
                )
        result = json.loads(output.getvalue())
        self.assertEqual(code, 0)
        self.assertEqual(result["mode"], "optimal")
        self.assertEqual(result["selected_profile"]["backend"], "cpu")
        self.assertEqual(result["constraints"]["allowed_backends"], ["cpu"])
        self.assertEqual(result["application"], "not_applied")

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
                code = main(
                    [
                        "recommend",
                        "--config",
                        str(paths["config"]),
                        "--hardware",
                        str(paths["hardware"]),
                        "--model-fingerprint",
                        str(paths["model"]),
                        "--calibration",
                        str(paths["calibration"]),
                        "--cpu-binary",
                        str(root / "asm-llm-safe"),
                        "--gpu-binary",
                        str(root / "asm-llm-gpu-volta"),
                        "--physical-gates",
                        str(paths["gates"]),
                        "--visible-gpu-uuid",
                        self.volta_config["selection"]["device_uuid"],
                    ]
                )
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
        self.assertIn(
            "physical_safety_gate_not_cleared:p0_7_gpu1_bounded", result["rejection_reasons"]
        )

    def test_volta_capability_passes_only_when_gate_is_explicitly_true(self) -> None:
        result = self.evaluate(
            self.volta_config, self.t5500, self.qwen3, {"p0_7_gpu1_bounded": True}
        )
        self.assertEqual(result["status"], "eligible")
        self.assertEqual(
            result["selected_device_uuid"], self.volta_config["selection"]["device_uuid"]
        )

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
        self.assertIn(
            "cuda_visible_devices_must_contain_only_selected_uuid", result["rejection_reasons"]
        )

    def test_qwen4_is_rejected_by_current_qwen3_runtime_contract(self) -> None:
        config = copy.deepcopy(self.cpu_config)
        config["model"]["sha256"] = self.qwen4["model"]["weights"][0]["sha256"]
        result = self.evaluate(config, self.fedora, self.qwen4, {})
        self.assertEqual(result["status"], "ineligible")
        self.assertIn(
            "model_architecture_not_supported_by_current_runtime", result["rejection_reasons"]
        )

    def test_hash_mismatch_and_unvalidated_backend_are_reported(self) -> None:
        config = copy.deepcopy(self.volta_config)
        config["model"]["sha256"] = "a" * 64
        result = self.evaluate(config, self.t5500, self.qwen3, {"p0_7_gpu1_bounded": True})
        self.assertIn("model_sha256_does_not_match_fingerprint", result["rejection_reasons"])
        rtx = copy.deepcopy(config)
        rtx["model"]["sha256"] = self.qwen3["model"]["weights"][0]["sha256"]
        rtx["selection"] = {
            "backend": "cuda-sm80",
            "device_uuid": self.fedora["hardware"]["gpus"][0]["uuid"],
        }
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
            code = main(
                ["dump", "--config", str(EVIDENCE / "2026-12-08-p5-1-runtime-config-cpu.json")]
            )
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
                code = main(
                    [
                        "validate",
                        "--config",
                        str(config_path),
                        "--hardware",
                        str(EVIDENCE / "2026-12-08-p4-1-hardware-fingerprint-fedora.json"),
                        "--model-fingerprint",
                        str(EVIDENCE / "2026-12-08-p5-2-model-fingerprint-qwen3.json"),
                    ]
                )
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
            model["fingerprints"]["runtime_contract_sha256"] = canonical_digest(
                {"model_sha256": model_hash, "runtime_contract": model["runtime_contract"]}
            )
            config_path = root / "config.json"
            model_path = root / "model-fingerprint.json"
            config_path.write_text(json.dumps(config))
            model_path.write_text(json.dumps(model))
            output = io.StringIO()
            with (
                mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}),
                contextlib.redirect_stdout(output),
            ):
                code = main(
                    [
                        "validate",
                        "--config",
                        str(config_path),
                        "--hardware",
                        str(EVIDENCE / "2026-12-08-p4-1-hardware-fingerprint-fedora.json"),
                        "--model-fingerprint",
                        str(model_path),
                    ]
                )
            result = json.loads(output.getvalue())
            self.assertEqual(code, 0)
            self.assertEqual(result["status"], "eligible")
            self.assertTrue(result["model_file_verified"])

    def evaluate(self, config: dict, hardware: dict, model: dict, gates: dict) -> dict:
        artifacts = model.get("model", {}).get("weights", [])
        verified_hash = artifacts[0].get("sha256") if artifacts else None
        visible = (
            [config["selection"]["device_uuid"]]
            if config["selection"]["backend"] != "cpu"
            else None
        )
        return validate_config(config, hardware, model, gates, verified_hash, visible)  # type: ignore[no-any-return]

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
        model["fingerprints"]["runtime_contract_sha256"] = canonical_digest(
            {
                "model_sha256": model_hash,
                "runtime_contract": model["runtime_contract"],
            }
        )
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
        unpinned = json.loads(
            (EVIDENCE / "2026-12-08-p4-5a-t5500-cpu/affinity/calibration.json").read_text()
        )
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

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as handle:
            json.dump(config, handle)
            return Path(handle.name)


if __name__ == "__main__":
    unittest.main()
