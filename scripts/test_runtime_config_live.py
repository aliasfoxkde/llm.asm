#!/usr/bin/env python3
"""Tests for read-only live checks shared by calibration and profile application."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from runtime_config_live import LiveCheckError, check_live_gpu, configured_power_limit_watts  # noqa: E402

HARDWARE = json.loads(
    (ROOT / "docs/history/evidence/2026-12-08-p4-1-hardware-fingerprint-t5500.json").read_text()
)
GPU_UUID = "GPU-027a17b6-6c89-5218-6011-b90f4980362d"
GPU_QUERY = f"{GPU_UUID}, Tesla V100-SXM2-16GB, 7.0, 16384, 0, 0, 150, 580.196.07\n"


class RuntimeConfigLiveTests(unittest.TestCase):
    def test_configured_power_limit_uses_latest_matching_observation(self) -> None:
        hardware = json.loads(json.dumps(HARDWARE))
        hardware["runtime_observations"].append(
            {"gpus": [{"uuid": GPU_UUID, "configured_power_limit_w": 125.0}]}
        )
        self.assertEqual(configured_power_limit_watts(hardware, GPU_UUID), 125.0)

    def test_live_gpu_check_verifies_identity_limit_idle_and_process_list(self) -> None:
        responses = [
            CompletedProcess([], 0, GPU_QUERY, ""),
            CompletedProcess([], 0, "", ""),
        ]
        with mock.patch("runtime_config_live.subprocess.run", side_effect=responses) as run:
            snapshot = check_live_gpu(HARDWARE, "cuda-volta", GPU_UUID, 150.0)
        self.assertEqual(snapshot["device_uuid"], GPU_UUID)
        self.assertEqual(snapshot["memory_used_mib"], 0)
        self.assertEqual(snapshot["power_limit_watts"], 150.0)
        self.assertEqual(run.call_count, 2)
        self.assertIn(GPU_UUID, run.call_args_list[0].args[0])
        self.assertIn(GPU_UUID, run.call_args_list[1].args[0])

    def test_live_gpu_check_rejects_busy_device_before_process_query(self) -> None:
        busy = GPU_QUERY.replace(", 16384, 0, 0, 150,", ", 16384, 1024, 80, 150,")
        with mock.patch(
            "runtime_config_live.subprocess.run",
            return_value=CompletedProcess([], 0, busy, ""),
        ) as run:
            with self.assertRaisesRegex(LiveCheckError, "selected_gpu_not_idle"):
                check_live_gpu(HARDWARE, "cuda-volta", GPU_UUID, 150.0)
        self.assertEqual(run.call_count, 1)

    def test_live_gpu_check_rejects_power_limit_drift(self) -> None:
        changed = GPU_QUERY.replace(", 16384, 0, 0, 150,", ", 16384, 0, 0, 125,")
        with mock.patch(
            "runtime_config_live.subprocess.run",
            return_value=CompletedProcess([], 0, changed, ""),
        ):
            with self.assertRaisesRegex(LiveCheckError, "live_gpu_power_limit_mismatch"):
                check_live_gpu(HARDWARE, "cuda-volta", GPU_UUID, 150.0)

    def test_power_limit_fails_closed_when_snapshot_lacks_matching_value(self) -> None:
        with self.assertRaisesRegex(LiveCheckError, "gpu_configured_power_limit_missing"):
            configured_power_limit_watts(HARDWARE, "GPU-missing")


if __name__ == "__main__":
    unittest.main()
