#!/usr/bin/env python3
"""Tests for bounded first-run calibration and profile generation."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
import time
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from first_run_calibration import (
    BudgetExceeded,
    CalibrationError,
    LiveCheckError,
    main,
    parse_output,
    run_probe,
    summarize,
)  # noqa: E402
from runtime_config_cli import canonical_digest  # noqa: E402

EVIDENCE = ROOT / "docs/history/evidence"


class FirstRunCalibrationTests(unittest.TestCase):
    def test_parse_runtime_output(self) -> None:
        parsed = parse_output(
            "PROMPT_TOKENS:1,2\nGEN_TOKENS:7,8\n"
            "[asm-llm] prefill: 2 tok in 1 ms (2000.00 tok/s)\n"
            "[asm-llm] decode : 2 tok in 2 ms (1000.00 tok/s)\n"
        )
        self.assertEqual(parsed["generated_token_ids"], [7, 8])
        self.assertEqual(parsed["prefill_tokens_per_second"], 2000)
        self.assertEqual(parsed["decode_tokens_per_second"], 1000)

    def test_parse_rejects_missing_metrics(self) -> None:
        with self.assertRaises(CalibrationError):
            parse_output("GEN_TOKENS:1\n")

    def test_summary_uses_median_ranges_and_checks_repeatability(self) -> None:
        runs = [
            {
                "prefill_tokens_per_second": speed,
                "decode_tokens_per_second": speed / 2,
                "generated_token_ids": [7],
            }
            for speed in (10.0, 30.0, 20.0)
        ]
        result = summarize(runs)
        self.assertEqual(
            result["prefill_tokens_per_second"], {"median": 20.0, "range": [10.0, 30.0]}
        )
        self.assertEqual(result["decode_tokens_per_second"]["median"], 10.0)
        self.assertTrue(result["token_sequences_consistent"])

    def test_probe_timeout_stops_work_when_budget_expires(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            binary = directory / "slow-runtime"
            binary.write_text("#!/usr/bin/env python3\nimport time\ntime.sleep(2)\n")
            binary.chmod(0o755)
            model = directory / "fixture.asmbin"
            model.write_bytes(b"fixture")
            log = directory / "probe.log"
            with self.assertRaises(BudgetExceeded):
                run_probe(binary, model, "1,2", 1, 256, 1, log, time.monotonic() + 0.05, None, None)
            self.assertTrue(log.is_file())

    def test_cpu_calibration_emits_profile_bound_to_verified_fingerprints(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            model_file = directory / "fixture.asmbin"
            model_file.write_bytes(b"deterministic calibration model fixture")
            model_sha = hashlib.sha256(model_file.read_bytes()).hexdigest()
            model = json.loads(
                (EVIDENCE / "2026-12-08-p5-2-model-fingerprint-qwen3.json").read_text()
            )
            model["model"]["weights"][0]["sha256"] = model_sha
            model["fingerprints"]["model_sha256"] = canonical_digest(model["model"])
            model["fingerprints"]["runtime_contract_sha256"] = canonical_digest(
                {
                    "model_sha256": model["fingerprints"]["model_sha256"],
                    "runtime_contract": model["runtime_contract"],
                }
            )
            model_path = directory / "model-fingerprint.json"
            model_path.write_text(json.dumps(model))
            fake_binary = directory / "fake-runtime"
            fake_binary.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "threads = int(sys.argv[sys.argv.index('-t') + 1])\n"
                "prefill, decode = (1, 1) if threads == 1 else (4, 3)\n"
                "print('GEN_TOKENS:7,8')\n"
                "print(f'[asm-llm] prefill: 2 tok in 1 ms ({prefill}.00 tok/s)')\n"
                "print(f'[asm-llm] decode : 2 tok in 1 ms ({decode}.00 tok/s)')\n"
            )
            fake_binary.chmod(0o755)
            output = directory / "calibration-output"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = main(
                    [
                        "--config",
                        str(EVIDENCE / "2026-12-08-p5-1-runtime-config-cpu.json"),
                        "--hardware",
                        str(EVIDENCE / "2026-12-08-p4-1-hardware-fingerprint-fedora.json"),
                        "--model-fingerprint",
                        str(model_path),
                        "--model-file",
                        str(model_file),
                        "--cpu-binary",
                        str(fake_binary),
                        "--cpu-threads",
                        "1,2",
                        "--cpu-repetitions",
                        "2",
                        "--prompt-ids",
                        "1,2",
                        "--context-tokens",
                        "256",
                        "--max-new-tokens",
                        "2",
                        "--budget-seconds",
                        "10",
                        "--output",
                        str(output),
                    ]
                )
            result = json.loads(stdout.getvalue())
            profile = json.loads((output / "profile.json").read_text())
            self.assertEqual(code, 0)
            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["model_file_sha256"], model_sha)
            self.assertEqual(profile["threads"], 2)
            self.assertIsNone(profile["device_uuid"])
            self.assertIsNone(profile["cross_backend_token_parity"])
            self.assertEqual(len(result["candidates"][0]["runs"]), 2)
            self.assertTrue((output / "cpu-threads-1-repeat-1.log").is_file())
            self.assertTrue((output / "cpu-threads-2-repeat-2.log").is_file())

    def test_gpu_calibration_checks_live_state_before_each_probe(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            model_file = directory / "fixture.asmbin"
            model_file.write_bytes(b"deterministic calibration model fixture")
            model_sha = hashlib.sha256(model_file.read_bytes()).hexdigest()
            model = json.loads(
                (EVIDENCE / "2026-12-08-p5-2-model-fingerprint-qwen3.json").read_text()
            )
            model["model"]["weights"][0]["sha256"] = model_sha
            model["fingerprints"]["model_sha256"] = canonical_digest(model["model"])
            model["fingerprints"]["runtime_contract_sha256"] = canonical_digest(
                {
                    "model_sha256": model["fingerprints"]["model_sha256"],
                    "runtime_contract": model["runtime_contract"],
                }
            )
            model_path = directory / "model-fingerprint.json"
            model_path.write_text(json.dumps(model))
            runtime = directory / "fake-runtime"
            runtime.write_text(
                "#!/usr/bin/env python3\n"
                "print('GEN_TOKENS:7,8')\n"
                "print('[asm-llm] prefill: 2 tok in 1 ms (1000.00 tok/s)')\n"
                "print('[asm-llm] decode : 2 tok in 1 ms (1000.00 tok/s)')\n"
            )
            runtime.chmod(0o755)
            hardware = EVIDENCE / "2026-12-08-p4-1-hardware-fingerprint-t5500.json"
            gates = directory / "gates.json"
            gates.write_text(json.dumps({"p0_7_gpu1_bounded": True}))
            output = directory / "output"
            live = {
                "device_uuid": "GPU-027a17b6-6c89-5218-6011-b90f4980362d",
                "name": "Tesla V100-SXM2-16GB",
                "compute_capability": "7.0",
                "driver_version": "580.196.07",
                "memory_total_mib": 16384,
                "memory_used_mib": 0,
                "utilization_percent": 0.0,
                "power_limit_watts": 150.0,
                "compute_processes": [],
            }
            stdout = io.StringIO()
            with mock.patch(
                "first_run_calibration.check_live_gpu", return_value=live
            ) as live_check:
                with contextlib.redirect_stdout(stdout):
                    code = main(
                        [
                            "--config",
                            str(EVIDENCE / "2026-12-08-p5-1-runtime-config-cpu.json"),
                            "--hardware",
                            str(hardware),
                            "--model-fingerprint",
                            str(model_path),
                            "--model-file",
                            str(model_file),
                            "--cpu-binary",
                            str(runtime),
                            "--gpu-binary",
                            str(runtime),
                            "--gpu-backend",
                            "cuda-volta",
                            "--gpu-uuid",
                            live["device_uuid"],
                            "--gpu-lock",
                            str(directory / "gpu.lock"),
                            "--physical-gates",
                            str(gates),
                            "--cpu-threads",
                            "1",
                            "--cpu-repetitions",
                            "1",
                            "--gpu-repetitions",
                            "2",
                            "--prompt-ids",
                            "1,2",
                            "--context-tokens",
                            "256",
                            "--max-new-tokens",
                            "2",
                            "--budget-seconds",
                            "10",
                            "--output",
                            str(output),
                        ]
                    )
            result = json.loads(stdout.getvalue())
            self.assertEqual(code, 0)
            self.assertEqual(result["status"], "complete")
            self.assertEqual(live_check.call_count, 3)
            self.assertEqual(
                [entry["stage"] for entry in result["gpu_live_preflights"]],
                ["before_calibration", "before_probe_1", "before_probe_2"],
            )

    def test_gpu_calibration_rejects_live_busy_device_before_creating_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            model_file = directory / "fixture.asmbin"
            model_file.write_bytes(b"fixture")
            model_sha = hashlib.sha256(model_file.read_bytes()).hexdigest()
            model = json.loads(
                (EVIDENCE / "2026-12-08-p5-2-model-fingerprint-qwen3.json").read_text()
            )
            model["model"]["weights"][0]["sha256"] = model_sha
            model["fingerprints"]["model_sha256"] = canonical_digest(model["model"])
            model["fingerprints"]["runtime_contract_sha256"] = canonical_digest(
                {
                    "model_sha256": model["fingerprints"]["model_sha256"],
                    "runtime_contract": model["runtime_contract"],
                }
            )
            model_path = directory / "model-fingerprint.json"
            model_path.write_text(json.dumps(model))
            binary = directory / "fake-runtime"
            binary.write_text("#!/usr/bin/env python3\nraise SystemExit('must not execute')\n")
            binary.chmod(0o755)
            gates = directory / "gates.json"
            gates.write_text(json.dumps({"p0_7_gpu1_bounded": True}))
            output = directory / "output"
            stderr = io.StringIO()
            with mock.patch(
                "first_run_calibration.check_live_gpu",
                side_effect=LiveCheckError("selected_gpu_not_idle"),
            ):
                with contextlib.redirect_stderr(stderr):
                    code = main(
                        [
                            "--config",
                            str(EVIDENCE / "2026-12-08-p5-1-runtime-config-cpu.json"),
                            "--hardware",
                            str(EVIDENCE / "2026-12-08-p4-1-hardware-fingerprint-t5500.json"),
                            "--model-fingerprint",
                            str(model_path),
                            "--model-file",
                            str(model_file),
                            "--cpu-binary",
                            str(binary),
                            "--gpu-binary",
                            str(binary),
                            "--gpu-backend",
                            "cuda-volta",
                            "--gpu-uuid",
                            "GPU-027a17b6-6c89-5218-6011-b90f4980362d",
                            "--gpu-lock",
                            str(directory / "gpu.lock"),
                            "--physical-gates",
                            str(gates),
                            "--cpu-threads",
                            "1",
                            "--cpu-repetitions",
                            "1",
                            "--gpu-repetitions",
                            "1",
                            "--prompt-ids",
                            "1,2",
                            "--context-tokens",
                            "256",
                            "--max-new-tokens",
                            "2",
                            "--budget-seconds",
                            "10",
                            "--output",
                            str(output),
                        ]
                    )
            self.assertEqual(code, 2)
            self.assertIn("gpu_live_preflight_failed:selected_gpu_not_idle", stderr.getvalue())
            self.assertFalse(output.exists())

    def test_published_t5500_calibration_matches_json_schemas(self) -> None:
        try:
            from jsonschema import Draft202012Validator, FormatChecker
            from referencing import Registry, Resource
        except ImportError:
            self.skipTest("optional jsonschema package is unavailable")
        formats = ROOT / "docs/formats"
        profile_schema = json.loads((formats / "calibrated-profile-v1.schema.json").read_text())
        calibration_schema = json.loads(
            (formats / "first-run-calibration-v1.schema.json").read_text()
        )
        Draft202012Validator.check_schema(profile_schema)
        Draft202012Validator.check_schema(calibration_schema)
        registry = Registry().with_resource(
            profile_schema["$id"], Resource.from_contents(profile_schema)
        )
        evidence = ROOT / "docs/history/evidence/2026-12-08-p4-4-first-run-calibration-t5500/final"
        calibration = json.loads((evidence / "calibration.json").read_text())
        profile = json.loads((evidence / "profile.json").read_text())
        Draft202012Validator(
            calibration_schema, registry=registry, format_checker=FormatChecker()
        ).validate(calibration)
        Draft202012Validator(profile_schema, format_checker=FormatChecker()).validate(profile)


if __name__ == "__main__":
    unittest.main()
