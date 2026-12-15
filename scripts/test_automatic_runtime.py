#!/usr/bin/env python3
"""Tests for the staged Automatic calibration/recommend/apply workflow."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from automatic_runtime import main  # noqa: E402


class AutomaticRuntimeTests(unittest.TestCase):
    def _inputs(self, root: Path, output: Path) -> list[str]:
        model = root / "model.asmbin"
        model.write_bytes(b"automatic workflow fixture")
        config = {
            "model": {"path": str(model), "sha256": "placeholder"},
            "selection": {"backend": "cpu", "device_uuid": None},
            "runtime": {"threads": 1, "context_tokens": 256, "max_new_tokens": 8},
            "sampling": {"temperature": 0, "top_p": 1, "seed": 1, "think": False},
        }
        from runtime_config_cli import file_sha256

        config["model"]["sha256"] = file_sha256(model)  # type: ignore[index]
        config_file = root / "config.json"
        config_file.write_text(json.dumps(config))
        for name, content in (("hardware.json", "{}"), ("fingerprint.json", "{}")):
            (root / name).write_text(content)
        binary = root / "runtime"
        binary.write_bytes(b"runtime fixture")
        binary.chmod(0o755)
        return [
            "--config",
            str(config_file),
            "--hardware",
            str(root / "hardware.json"),
            "--model-fingerprint",
            str(root / "fingerprint.json"),
            "--model-file",
            str(model),
            "--cpu-binary",
            str(binary),
            "--prompt-ids",
            "1,2",
            "--prompt",
            "Say hello.",
            "--context-tokens",
            "256",
            "--max-new-tokens",
            "8",
            "--output",
            str(output),
        ]

    def test_plan_only_records_each_stage_without_applying(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "run"
            arguments = [
                *self._inputs(root, output),
                "--context-tokens",
                "512",
                "--max-new-tokens",
                "12",
                "--plan-only",
            ]

            def calibrate(argv: list[str]) -> int:
                destination = Path(argv[argv.index("--output") + 1])
                destination.mkdir()
                (destination / "calibration.json").write_text(json.dumps({"status": "complete"}))
                print(json.dumps({"status": "complete"}))
                return 0

            def recommend(_argv: list[str]) -> int:
                print(
                    json.dumps(
                        {
                            "status": "selected",
                            "selected_profile": {"backend": "cpu"},
                            "decision_reasons": ["fixture"],
                        }
                    )
                )
                return 0

            def plan(_argv: list[str]) -> int:
                print(json.dumps({"status": "planned", "application": "not_applied"}))
                return 0

            stdout = io.StringIO()
            with (
                mock.patch("first_run_calibration.main", side_effect=calibrate) as calibrate_mock,
                mock.patch("runtime_config_cli.main", side_effect=recommend),
                mock.patch("runtime_config_runner.main", side_effect=plan) as apply,
                contextlib.redirect_stdout(stdout),
            ):
                code = main(arguments)

            result = json.loads(stdout.getvalue())
            self.assertEqual(code, 0)
            self.assertEqual(result["status"], "planned")
            self.assertEqual(result["application"], "not_applied")
            self.assertTrue((output / "recommendation.json").is_file())
            self.assertTrue((output / "application.json").is_file())
            self.assertFalse((output / "failure.json").exists())
            self.assertNotIn("--execute", apply.call_args.args[0])
            calibration_arguments = calibrate_mock.call_args.args[0]
            self.assertEqual(
                calibration_arguments[calibration_arguments.index("--context-tokens") + 1], "512"
            )
            self.assertEqual(
                calibration_arguments[calibration_arguments.index("--max-new-tokens") + 1], "12"
            )
            try:
                from jsonschema import Draft202012Validator
            except ImportError:
                return
            schema = json.loads(
                (ROOT / "docs/formats/automatic-runtime-v1.schema.json").read_text()
            )
            Draft202012Validator.check_schema(schema)
            Draft202012Validator(schema).validate(result)

    def test_default_workflow_executes_and_records_failure_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "run"
            arguments = self._inputs(root, output)

            def calibrate(argv: list[str]) -> int:
                destination = Path(argv[argv.index("--output") + 1])
                destination.mkdir()
                (destination / "calibration.json").write_text(json.dumps({"status": "complete"}))
                print(json.dumps({"status": "complete"}))
                return 0

            def recommend(_argv: list[str]) -> int:
                print(json.dumps({"status": "selected", "selected_profile": {"backend": "cpu"}}))
                return 0

            def apply(argv: list[str]) -> int:
                self.assertIn("--execute", argv)
                print(json.dumps({"status": "completed", "application": "applied"}))
                return 0

            stderr = io.StringIO()
            stdout = io.StringIO()
            with (
                mock.patch("first_run_calibration.main", side_effect=calibrate),
                mock.patch("runtime_config_cli.main", side_effect=recommend),
                mock.patch("runtime_config_runner.main", side_effect=apply),
                contextlib.redirect_stderr(stderr),
                contextlib.redirect_stdout(stdout),
            ):
                code = main(arguments)

            result = json.loads(stdout.getvalue())
            self.assertEqual(code, 0)
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["application"], "applied")
            self.assertTrue((output / "automatic-result.json").is_file())
            self.assertEqual(stderr.getvalue(), "")

    def test_existing_output_rejects_before_calibration(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "run"
            output.mkdir()
            arguments = self._inputs(root, output)
            stderr = io.StringIO()
            with mock.patch("first_run_calibration.main") as calibrate:
                with contextlib.redirect_stderr(stderr):
                    code = main(arguments)
            self.assertEqual(code, 2)
            calibrate.assert_not_called()
            self.assertTrue((output / "failure.json").exists() is False)

    def test_runtime_error_preserves_applied_state_and_nonzero_exit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "run"
            arguments = self._inputs(root, output)

            def calibrate(argv: list[str]) -> int:
                destination = Path(argv[argv.index("--output") + 1])
                destination.mkdir()
                (destination / "calibration.json").write_text(json.dumps({"status": "complete"}))
                print(json.dumps({"status": "complete"}))
                return 0

            def recommend(_argv: list[str]) -> int:
                print(json.dumps({"status": "selected", "selected_profile": {"backend": "cpu"}}))
                return 0

            def apply(_argv: list[str]) -> int:
                print(
                    json.dumps(
                        {
                            "status": "runtime_failed",
                            "application": "applied",
                            "runtime_exit_code": 1,
                        }
                    )
                )
                return 1

            stdout = io.StringIO()
            stderr = io.StringIO()
            with (
                mock.patch("first_run_calibration.main", side_effect=calibrate),
                mock.patch("runtime_config_cli.main", side_effect=recommend),
                mock.patch("runtime_config_runner.main", side_effect=apply),
                contextlib.redirect_stdout(stdout),
                contextlib.redirect_stderr(stderr),
            ):
                code = main(arguments)

            result = json.loads(stdout.getvalue())
            self.assertEqual(code, 1)
            self.assertEqual(result["status"], "runtime_failed")
            self.assertEqual(result["application"], "applied")
            self.assertFalse((output / "failure.json").exists())


if __name__ == "__main__":
    unittest.main()
