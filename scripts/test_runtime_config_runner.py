#!/usr/bin/env python3
"""Tests for applying provenance-checked Automatic recommendations."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from typing import Any
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


import test_runtime_config_cli as runtime_config_tests  # noqa: E402
from runtime_config_cli import (  # noqa: E402
    combine_calibrations,
    file_sha256,
    recommend_profile,
)
from runtime_config_runner import (  # noqa: E402
    ApplyError,
    _live_gpu_check,
    main,
    prepare_launch,
)


class RuntimeConfigRunnerTests(unittest.TestCase):
    fixture_factory: Any

    @classmethod
    def setUpClass(cls) -> None:
        fixture_type = runtime_config_tests.RuntimeConfigCliTests
        fixture_type.setUpClass()
        cls.fixture_factory = fixture_type()

    def fixture(self, root: Path) -> tuple[dict, dict, Path, Path]:
        inputs = self.fixture_factory.recommendation_inputs(root)
        inputs["physical_gates"] = {"p0_7_gpu1_bounded": True}
        recommendation = recommend_profile(**inputs)
        binary = root / "asm-llm-safe"
        binary.chmod(0o755)
        return inputs, recommendation, binary, root / "recommendation.json"

    def test_prepare_launch_revalidates_profile_and_materializes_cpu_arguments(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs, recommendation, binary, _ = self.fixture(root)
            plan = prepare_launch(
                recommendation=recommendation,
                calibration=inputs["calibration"],
                calibration_sha256=inputs["calibration_sha256"],
                hardware_doc=inputs["hardware_doc"],
                model_doc=inputs["model_doc"],
                physical_gates=inputs["physical_gates"],
                runtime_binary=binary,
                prompt="What is 2 + 2?",
                verified_model_sha256=inputs["verified_model_sha256"],
            )
        self.assertEqual(plan["status"], "planned")
        self.assertEqual(plan["backend"], "cpu")
        self.assertEqual(plan["environment"]["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(plan["environment"]["OMP_NUM_THREADS"], "5")
        self.assertIn("What is 2 + 2?", plan["argv"])
        self.assertEqual(plan["argv"][plan["argv"].index("-t") + 1], "5")
        self.assertEqual(plan["preflight"]["status"], "eligible")

    def test_prepare_launch_rejects_tampered_profile_and_binary(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs, recommendation, binary, _ = self.fixture(root)
            bad_profile = json.loads(json.dumps(recommendation))
            bad_profile["selected_profile"]["profile_id"] = "0" * 64
            args = {
                "recommendation": bad_profile,
                "calibration": inputs["calibration"],
                "calibration_sha256": inputs["calibration_sha256"],
                "hardware_doc": inputs["hardware_doc"],
                "model_doc": inputs["model_doc"],
                "physical_gates": inputs["physical_gates"],
                "runtime_binary": binary,
                "prompt": "test",
                "verified_model_sha256": inputs["verified_model_sha256"],
            }
            with self.assertRaisesRegex(ApplyError, "recommendation_profile_id_mismatch"):
                prepare_launch(**args)
            wrong_binary = root / "wrong-runtime"
            wrong_binary.write_bytes(b"different runtime")
            wrong_binary.chmod(0o755)
            args["recommendation"] = recommendation
            args["runtime_binary"] = wrong_binary
            with self.assertRaisesRegex(ApplyError, "runtime_binary_sha256_mismatch"):
                prepare_launch(**args)

    def test_live_gpu_preflight_checks_identity_idle_state_and_cap(self) -> None:
        uuid = "GPU-027a17b6-6c89-5218-6011-b90f4980362d"
        hardware = {
            "hardware": {
                "gpus": [
                    {
                        "uuid": uuid,
                        "name": "Tesla V100-SXM2-16GB",
                        "compute_capability": "7.0",
                        "vram_bytes": 17179869184,
                    }
                ]
            },
            "execution_environment": {
                "backends": [
                    {"name": "cuda-volta-qwen3", "status": "tested", "driver_version": "580.196.07"}
                ]
            },
        }
        responses = [
            CompletedProcess(
                [], 0, f"{uuid}, Tesla V100-SXM2-16GB, 7.0, 16384, 0, 0, 150, 580.196.07\n", ""
            ),
            CompletedProcess([], 0, "", ""),
        ]
        with mock.patch("runtime_config_runner.subprocess.run", side_effect=responses):
            _live_gpu_check(hardware, "cuda-volta", uuid, 150)
        busy = [
            response
            for _ in range(5)
            for response in (
                CompletedProcess(
                    [],
                    0,
                    f"{uuid}, Tesla V100-SXM2-16GB, 7.0, 16384, 4096, 85, 150, 580.196.07\n",
                    "",
                ),
                CompletedProcess([], 0, "", ""),
            )
        ]
        with (
            mock.patch("runtime_config_runner.subprocess.run", side_effect=busy),
            mock.patch("runtime_config_live.time.sleep"),
            self.assertRaisesRegex(ApplyError, "selected_gpu_not_idle"),
        ):
            _live_gpu_check(hardware, "cuda-volta", uuid, 150)

    def test_execute_rechecks_live_cpu_then_runs_without_a_shell(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs, recommendation, binary, recommendation_path = self.fixture(root)
            calibration_path = root / "calibration.json"
            calibration_path.write_text(json.dumps(inputs["calibration"]))
            calibration, calibration_sha = combine_calibrations(
                [inputs["calibration"]], [file_sha256(calibration_path)]
            )
            inputs["calibration"] = calibration
            inputs["calibration_sha256"] = calibration_sha
            recommendation = recommend_profile(
                config=inputs["config"],
                calibration=calibration,
                hardware_doc=inputs["hardware_doc"],
                model_doc=inputs["model_doc"],
                physical_gates=inputs["physical_gates"],
                verified_model_sha256=inputs["verified_model_sha256"],
                cpu_binary_sha256=inputs["cpu_binary_sha256"],
                gpu_binary_sha256=inputs["gpu_binary_sha256"],
                visible_gpu_uuids=None,
                calibration_sha256=calibration_sha,
            )
            recommendation_path.write_text(json.dumps(recommendation))
            hardware_path = root / "hardware.json"
            hardware_path.write_text(json.dumps(inputs["hardware_doc"]))
            model_path = root / "model.json"
            model_path.write_text(json.dumps(inputs["model_doc"]))
            gates_path = root / "gates.json"
            gates_path.write_text(json.dumps(inputs["physical_gates"]))
            common_args = [
                "--recommendation",
                str(recommendation_path),
                "--calibration",
                str(calibration_path),
                "--hardware",
                str(hardware_path),
                "--model-fingerprint",
                str(model_path),
                "--physical-gates",
                str(gates_path),
                "--runtime-binary",
                str(binary),
                "--prompt",
                "What is 2 + 2?",
            ]
            safety_state_path = root / "runtime-safety.json"
            output = io.StringIO()
            process = CompletedProcess([], 0, "generated response\n", "")
            with contextlib.redirect_stdout(output):
                plan_result = main(common_args)
            plan = json.loads(output.getvalue())
            self.assertEqual(plan_result, 0)
            self.assertEqual(plan["status"], "planned")
            self.assertEqual(plan["application"], "not_applied")
            output = io.StringIO()
            with (
                mock.patch("runtime_config_runner._live_cpu_check"),
                mock.patch("runtime_config_runner.subprocess.run", return_value=process) as run,
                contextlib.redirect_stdout(output),
            ):
                result = main([*common_args, "--execute", "--safety-state", str(safety_state_path)])
            report = json.loads(output.getvalue())
            self.assertEqual(result, 0)
            self.assertEqual(report["status"], "completed")
            self.assertEqual(report["application"], "applied")
            self.assertEqual(report["runtime_stdout"], "generated response\n")
            from runtime_profile_safety import load_state

            safety_state = load_state(safety_state_path)
            self.assertEqual(safety_state["last_known_good_profile_id"], report["profile_id"])
            self.assertEqual(safety_state["active_sessions"], [])
            output = io.StringIO()
            with (
                mock.patch("runtime_config_runner._live_cpu_check"),
                mock.patch(
                    "runtime_config_runner.subprocess.run",
                    return_value=CompletedProcess([], 1, "", "simulated fault"),
                ),
                contextlib.redirect_stdout(output),
            ):
                failed_result = main(
                    [*common_args, "--execute", "--safety-state", str(safety_state_path)]
                )
            failed_report = json.loads(output.getvalue())
            self.assertEqual(failed_result, 1)
            self.assertEqual(failed_report["status"], "runtime_failed")
            safety_state = load_state(safety_state_path)
            self.assertEqual(safety_state["active_profile_id"], report["profile_id"])
            self.assertEqual(safety_state["last_known_good_profile_id"], report["profile_id"])
            self.assertEqual(safety_state["active_sessions"], [])
            self.assertTrue(run.call_args.args[0][0].endswith("asm-llm-safe"))
            self.assertNotIn("shell", run.call_args.kwargs)
            self.assertEqual(run.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")

    def test_execute_gpu_profile_is_uuid_pinned_and_lock_held(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs = self.fixture_factory.recommendation_inputs(root)
            inputs["physical_gates"] = {"p0_7_gpu1_bounded": True}
            inputs["visible_gpu_uuids"] = [
                self.fixture_factory.volta_config["selection"]["device_uuid"]
            ]
            recommendation = recommend_profile(**inputs)
            self.assertEqual(recommendation["selected_profile"]["backend"], "cuda-volta")
            binary = root / "asm-llm-gpu-volta"
            binary.chmod(0o755)
            calibration_path = root / "calibration.json"
            calibration_path.write_text(json.dumps(inputs["calibration"]))
            calibration, calibration_sha = combine_calibrations(
                [inputs["calibration"]], [file_sha256(calibration_path)]
            )
            inputs["calibration"] = calibration
            inputs["calibration_sha256"] = calibration_sha
            recommendation = recommend_profile(
                config=inputs["config"],
                calibration=calibration,
                hardware_doc=inputs["hardware_doc"],
                model_doc=inputs["model_doc"],
                physical_gates=inputs["physical_gates"],
                verified_model_sha256=inputs["verified_model_sha256"],
                cpu_binary_sha256=inputs["cpu_binary_sha256"],
                gpu_binary_sha256=inputs["gpu_binary_sha256"],
                visible_gpu_uuids=inputs["visible_gpu_uuids"],
                calibration_sha256=calibration_sha,
            )
            recommendation_path = root / "recommendation.json"
            recommendation_path.write_text(json.dumps(recommendation))
            hardware_path = root / "hardware.json"
            hardware_path.write_text(json.dumps(inputs["hardware_doc"]))
            model_path = root / "model.json"
            model_path.write_text(json.dumps(inputs["model_doc"]))
            gates_path = root / "gates.json"
            gates_path.write_text(json.dumps(inputs["physical_gates"]))
            lock_path = root / "gpu.lock"
            output = io.StringIO()

            def run_with_lock(*args, **kwargs):
                self.assertTrue(lock_path.exists())
                return CompletedProcess([], 0, "gpu response\n", "")

            with (
                mock.patch("runtime_config_runner._live_gpu_check") as live_check,
                mock.patch(
                    "runtime_config_runner.subprocess.run", side_effect=run_with_lock
                ) as run,
                contextlib.redirect_stdout(output),
            ):
                result = main(
                    [
                        "--recommendation",
                        str(recommendation_path),
                        "--calibration",
                        str(calibration_path),
                        "--hardware",
                        str(hardware_path),
                        "--model-fingerprint",
                        str(model_path),
                        "--physical-gates",
                        str(gates_path),
                        "--runtime-binary",
                        str(binary),
                        "--prompt",
                        "What is 2 + 2?",
                        "--gpu-lock",
                        str(lock_path),
                        "--expected-power-limit-watts",
                        "150",
                        "--execute",
                    ]
                )
            report = json.loads(output.getvalue())
        self.assertEqual(result, 0)
        self.assertEqual(report["status"], "completed")
        self.assertEqual(
            report["environment"]["CUDA_VISIBLE_DEVICES"], inputs["visible_gpu_uuids"][0]
        )
        live_check.assert_called_once()
        run.assert_called_once()
        self.assertEqual(
            run.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], inputs["visible_gpu_uuids"][0]
        )


if __name__ == "__main__":
    unittest.main()
