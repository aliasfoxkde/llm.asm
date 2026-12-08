#!/usr/bin/env python3
"""Check the archived P5.7b.1 Qwen3 workload capture and claims."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/history/evidence/2026-12-08-p5-7b-qwen3-concise"
FIRST_CAPTURE = ROOT / "docs/history/evidence/2026-12-08-p5-7b-qwen3-workloads"


class WorkloadEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = json.loads((EVIDENCE / "manifest.json").read_text())

    def test_identity_hashes_match_pinned_inventory(self) -> None:
        inventory = json.loads(
            (ROOT / "docs/history/evidence/2026-12-08-p2-13h-t5500-current-source/manifest.json").read_text()
        )
        self.assertEqual(self.manifest["model"]["sha256"], inventory["model"]["sha256"])
        self.assertEqual(self.manifest["source"]["binary_sha256"]["cpu"], inventory["source"]["cpu_binary_sha256"])
        self.assertEqual(self.manifest["source"]["binary_sha256"]["gpu"], inventory["source"]["gpu_binary_sha256"])
        hashes = {}
        for line in (EVIDENCE / "artifact-sha256.txt").read_text().splitlines():
            digest, path = line.split(maxsplit=1)
            hashes[Path(path).name] = digest
        self.assertEqual(hashes["qwen3-0.6b-q8_0.asmbin"], inventory["model"]["sha256"])
        self.assertEqual(hashes["asm-llm-safe"], inventory["source"]["cpu_binary_sha256"])
        self.assertEqual(hashes["asm-llm-gpu-volta"], inventory["source"]["gpu_binary_sha256"])

    def test_all_eighteen_fixed_budget_runs_succeed(self) -> None:
        for task in ("general", "coding", "reasoning"):
            for backend in ("cpu", "gpu1"):
                for repetition in range(1, 4):
                    stem = EVIDENCE / f"{backend}-{task}-{repetition}"
                    result = stem.with_suffix(".time").read_text()
                    self.assertIn("Exit status: 0", result)
                    self.assertTrue(stem.with_suffix(".stderr").is_file())
                    self.assertTrue(stem.with_suffix(".stdout").is_file())

    def test_workload_outputs_are_repeat_stable_and_cross_backend_equal(self) -> None:
        for task in ("general", "coding", "reasoning"):
            outputs = {
                (EVIDENCE / f"{backend}-{task}-{repetition}.stdout").read_bytes()
                for backend in ("cpu", "gpu1")
                for repetition in range(1, 4)
            }
            self.assertEqual(len(outputs), 1, task)
        self.assertEqual((EVIDENCE / "cpu-general-1.stdout").read_text(), "Two plus two is four.\n")
        self.assertIn("def square(n):", (EVIDENCE / "cpu-coding-1.stdout").read_text())

    def test_reasoning_quality_followup_finishes_identically(self) -> None:
        cpu = (EVIDENCE / "cpu-reasoning-answer128.stdout").read_bytes()
        gpu = (EVIDENCE / "gpu1-reasoning-answer128.stdout").read_bytes()
        self.assertEqual(cpu, gpu)
        self.assertIn(b"60 km/h", cpu)
        for backend in ("cpu", "gpu1"):
            log = (EVIDENCE / f"{backend}-reasoning-answer128.stderr").read_text()
            self.assertRegex(log, r"decode : 112 tok in")
            self.assertIn("Exit status: 0", (EVIDENCE / f"{backend}-reasoning-answer128.time").read_text())

    def test_incomplete_capped_probe_is_preserved_and_gpu_cleanup_is_proven(self) -> None:
        self.assertIn("quality_status", self.manifest["measurements"]["arithmetic_reasoning_microtask"])
        self.assertEqual(
            self.manifest["measurements"]["arithmetic_reasoning_microtask"]["quality_status"],
            "incomplete_at_32_token_perf_cap",
        )
        before = (EVIDENCE / "gpu-before.csv").read_text()
        after = (EVIDENCE / "gpu-after.csv").read_text()
        gpu_uuid = self.manifest["host"]["gpu1"]["uuid"]
        self.assertRegex(before, rf"1, {re.escape(gpu_uuid)}, 0 MiB,")
        self.assertRegex(after, rf"1, {re.escape(gpu_uuid)}, 0 MiB,")
        self.assertEqual(self.manifest["gpu1_telemetry"]["sampled_maxima"]["power_w"], 132)
        self.assertLessEqual(132, self.manifest["gpu1_telemetry"]["configured_power_limit_w"])
        self.assertIn("14889 MiB", self.manifest["host"]["gpu0"])


if __name__ == "__main__":
    unittest.main()
