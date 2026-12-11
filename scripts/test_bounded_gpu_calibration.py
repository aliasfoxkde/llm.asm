#!/usr/bin/env python3
"""Safety and replay checks for the bounded GPU calibration adapter."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from bounded_gpu_calibration import main
from runtime_config_cli import canonical_digest
from runtime_config_live import LiveCheckError

GPU_UUID = "GPU-027a17b6-6c89-5218-6011-b90f4980362d"
EVIDENCE = ROOT / "docs/history/evidence"


class BoundedGpuCalibrationTests(unittest.TestCase):
    def _fixture(self, directory: Path) -> list[str]:
        model_file = directory / "fixture.asmbin"
        model_file.write_bytes(b"bounded GPU calibration fixture")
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
        model_path = directory / "model.json"
        model_path.write_text(json.dumps(model))
        binary = directory / "fake-runtime"
        lock_path = directory / "gpu.lock"
        binary.write_text(
            "#!/usr/bin/env python3\n"
            "import fcntl, os, sys\n"
            f"assert os.environ.get('CUDA_VISIBLE_DEVICES') == {GPU_UUID!r}\n"
            f"lock_fd = os.open({str(lock_path)!r}, os.O_RDWR)\n"
            "try:\n"
            "    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
            "except BlockingIOError:\n"
            "    pass\n"
            "else:\n"
            "    raise SystemExit('GPU lock was not held during probe')\n"
            "threads = int(sys.argv[sys.argv.index('-t') + 1])\n"
            "print('GEN_TOKENS:7,8')\n"
            "print(f'[asm-llm] prefill: 2 tok in 1 ms ({threads * 10}.00 tok/s)')\n"
            "print(f'[asm-llm] decode : 2 tok in 1 ms ({threads * 8}.00 tok/s)')\n"
        )
        binary.chmod(0o755)
        candidates = directory / "candidates.json"
        candidates.write_text(
            json.dumps(
                {
                    "candidates": [
                        {
                            "candidate_id": "gpu-1",
                            "stage": 0,
                            "threads": 1,
                            "estimated_seconds": 1.0,
                        },
                        {
                            "candidate_id": "gpu-2",
                            "stage": 1,
                            "threads": 2,
                            "parent_id": "gpu-1",
                            "estimated_seconds": 1.0,
                        },
                    ]
                }
            )
        )
        hardware = (
            EVIDENCE
            / "2026-12-08-p2-13h-t5500-current-source/hardware-fingerprint-current-source.json"
        )
        gates = directory / "physical-gates.json"
        gates.write_text(json.dumps({"p0_7_gpu1_bounded": True}))
        return [
            "--config",
            str(EVIDENCE / "2026-12-08-p5-1-runtime-config-cpu.json"),
            "--hardware",
            str(hardware),
            "--model-fingerprint",
            str(model_path),
            "--model-file",
            str(model_file),
            "--gpu-binary",
            str(binary),
            "--candidates",
            str(candidates),
            "--gpu-lock",
            str(lock_path),
            "--physical-gates",
            str(gates),
            "--gpu-uuid",
            GPU_UUID,
            "--prompt-ids",
            "1,2",
            "--context-tokens",
            "256",
            "--max-new-tokens",
            "2",
            "--budget-seconds",
            "10",
            "--repeats",
            "2",
            "--output",
            str(directory / "result"),
        ]

    def test_gpu_probes_are_uuid_gated_repeated_and_preserved(self) -> None:
        live = {
            "device_uuid": GPU_UUID,
            "name": "Tesla V100-SXM2-16GB",
            "compute_capability": "7.0",
            "driver_version": "580.196.07",
            "memory_total_mib": 16384,
            "memory_used_mib": 0,
            "utilization_percent": 0.0,
            "power_limit_watts": 150.0,
            "compute_processes": [],
        }
        with tempfile.TemporaryDirectory() as temporary:
            args = self._fixture(Path(temporary))
            stdout = io.StringIO()
            with (
                mock.patch(
                    "bounded_gpu_calibration.check_live_gpu", return_value=live
                ) as check,
                contextlib.redirect_stdout(stdout),
            ):
                code = main(args)
            self.assertEqual(code, 0)
            result = json.loads(stdout.getvalue())
            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["gpu_uuid"], GPU_UUID)
            self.assertGreaterEqual(len(result["observations"]), 3)
            self.assertEqual(check.call_count, 2 * len(result["observations"]) + 2)
            self.assertTrue((Path(args[-1]) / "search.json").is_file())
            self.assertEqual(
                len(list(Path(args[-1]).glob("probe-*.log"))),
                len(result["observations"]),
            )

    def test_busy_gpu_fails_before_probe_or_output_creation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            args = self._fixture(Path(temporary))
            output = Path(args[-1])
            stderr = io.StringIO()
            with (
                mock.patch(
                    "bounded_gpu_calibration.check_live_gpu",
                    side_effect=LiveCheckError("selected_gpu_not_idle"),
                ),
                contextlib.redirect_stderr(stderr),
            ):
                code = main(args)
            self.assertEqual(code, 2)
            self.assertIn("selected_gpu_not_idle", stderr.getvalue())
            self.assertFalse(output.exists())

    def test_parity_failure_cannot_produce_a_completed_search(self) -> None:
        live = {
            "device_uuid": GPU_UUID,
            "name": "Tesla V100-SXM2-16GB",
            "compute_capability": "7.0",
            "driver_version": "580.196.07",
            "memory_total_mib": 16384,
            "memory_used_mib": 0,
            "utilization_percent": 0.0,
            "power_limit_watts": 150.0,
            "compute_processes": [],
        }
        with tempfile.TemporaryDirectory() as temporary:
            args = self._fixture(Path(temporary))
            binary = Path(args[args.index("--gpu-binary") + 1])
            binary.write_text(
                "#!/usr/bin/env python3\nprint('invalid runtime output')\n"
            )
            output = Path(args[-1])
            stderr = io.StringIO()
            with (
                mock.patch("bounded_gpu_calibration.check_live_gpu", return_value=live),
                contextlib.redirect_stderr(stderr),
            ):
                code = main(args)
            self.assertEqual(code, 2)
            self.assertIn("no_valid_gpu_candidate", stderr.getvalue())
            self.assertFalse((output / "search.json").exists())


if __name__ == "__main__":
    unittest.main()
