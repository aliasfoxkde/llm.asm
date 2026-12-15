#!/usr/bin/env python3
"""Check the archived P5.7b.1 Qwen3 workload capture and claims."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import statistics
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/history/evidence/2026-12-08-p5-7b-qwen3-concise"
LONG_CONTEXT = ROOT / "docs/history/evidence/2026-12-08-p5-7b-qwen3-long-context"
CONCURRENCY = ROOT / "docs/history/evidence/2026-12-08-p5-7b-qwen3-concurrency"
GPU_CONCURRENCY = ROOT / "docs/history/evidence/2026-12-08-p5-7b-gpu-concurrency"
NATURAL_CONTEXT = ROOT / "docs/history/evidence/2026-12-08-p5-7b-natural-context"


class WorkloadEvidenceTests(unittest.TestCase):
    manifest: Any

    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = json.loads((EVIDENCE / "manifest.json").read_text())

    def test_identity_hashes_match_pinned_inventory(self) -> None:
        inventory = json.loads(
            (
                ROOT / "docs/history/evidence/2026-12-08-p2-13h-t5500-current-source/manifest.json"
            ).read_text()
        )
        self.assertEqual(self.manifest["model"]["sha256"], inventory["model"]["sha256"])
        self.assertEqual(
            self.manifest["source"]["binary_sha256"]["cpu"],
            inventory["source"]["cpu_binary_sha256"],
        )
        self.assertEqual(
            self.manifest["source"]["binary_sha256"]["gpu"],
            inventory["source"]["gpu_binary_sha256"],
        )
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
            self.assertIn(
                "Exit status: 0", (EVIDENCE / f"{backend}-reasoning-answer128.time").read_text()
            )

    def test_incomplete_capped_probe_is_preserved_and_gpu_cleanup_is_proven(self) -> None:
        self.assertIn(
            "quality_status", self.manifest["measurements"]["arithmetic_reasoning_microtask"]
        )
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

    def test_repeated_synthetic_long_prefill_matches_manifest_and_cleans_up(self) -> None:
        manifest = json.loads((LONG_CONTEXT / "manifest.json").read_text())
        outputs = []
        rates = []
        for repetition in range(1, 4):
            stem = LONG_CONTEXT / f"gpu1-long-prefill-{repetition}"
            log = stem.with_suffix(".stderr").read_text()
            outputs.append(re.search(r"GEN_TOKENS:(\d+)", log).group(1))  # type: ignore[union-attr]
            rates.append(
                float(re.search(r"prefill: 1024 tok in [\d.]+ ms \(([\d.]+) tok/s\)", log).group(1))  # type: ignore[union-attr]
            )
            self.assertIn("Exit status: 0", stem.with_suffix(".time").read_text())
        self.assertEqual(outputs, ["38297"] * 3)
        self.assertEqual(len(set(rates)), 3)
        self.assertEqual(manifest["workload"]["prompt_token_count"], 1024)
        self.assertEqual(manifest["measurements"]["prefill_tokens_per_second"]["median"], 516.85)
        self.assertIn(
            manifest["workload"]["prompt_token_ids_sha256"],
            (LONG_CONTEXT / "prompt-token-ids.sha256").read_text(),
        )
        self.assertEqual(manifest["gpu1_telemetry"]["sampled_maxima"]["power_w"], 147)
        self.assertLessEqual(147, manifest["host"]["configured_power_limit_w"])
        after = (LONG_CONTEXT / "gpu-after.csv").read_text()
        self.assertRegex(after, rf"1, {re.escape(manifest['host']['gpu_uuid'])}, 0 MiB,")

    def test_two_request_cpu_concurrency_matches_serial_quality_and_manifest(self) -> None:
        manifest = json.loads((CONCURRENCY / "manifest.json").read_text())
        expected = manifest["workload"]["expected_response"].encode()
        serial_outputs = []  # type: ignore[var-annotated]
        concurrent_outputs = []  # type: ignore[var-annotated]
        for repetition in range(1, 4):
            for slot in ("a", "b"):
                for mode, records in (
                    ("serial", serial_outputs),
                    ("concurrent", concurrent_outputs),
                ):
                    stem = CONCURRENCY / f"{mode}-{repetition}-{slot}"
                    records.append(stem.with_suffix(".stdout").read_bytes())
                    self.assertIn("Exit status: 0", stem.with_suffix(".time").read_text())
        self.assertTrue(all(result == expected for result in serial_outputs + concurrent_outputs))
        self.assertEqual(len(set(serial_outputs + concurrent_outputs)), 1)
        self.assertAlmostEqual(
            manifest["measurements"]["serial_pair_wall_seconds"]["median"], 86.922, places=3
        )
        self.assertAlmostEqual(
            manifest["measurements"]["concurrent_pair_wall_seconds"]["median"], 43.769, places=3
        )
        self.assertAlmostEqual(
            manifest["measurements"]["aggregate_throughput_speedup"], 1.986, places=3
        )
        self.assertTrue(manifest["quality"]["all_outputs_equal_expected"])
        self.assertIn("0 MiB", (CONCURRENCY / "gpu-after.csv").read_text())

    def test_two_request_gpu_concurrency_matches_serial_and_isolates_gpu0(self) -> None:
        manifest = json.loads((GPU_CONCURRENCY / "manifest.json").read_text())
        prior = json.loads((EVIDENCE / "manifest.json").read_text())
        self.assertEqual(manifest["model"]["sha256"], prior["model"]["sha256"])
        self.assertEqual(
            manifest["source"]["gpu_binary_sha256"], prior["source"]["binary_sha256"]["gpu"]
        )
        self.assertEqual(
            manifest["source"]["runner_sha256"],
            hashlib.sha256(
                (ROOT / "scripts/benchmark_p5_7b_gpu_concurrency.sh").read_bytes()
            ).hexdigest(),
        )
        expected = manifest["workload"]["expected_output"].encode()
        outputs = []
        for mode in ("serial", "concurrent"):
            for repetition in range(1, 4):
                for slot in ("a", "b"):
                    stem = GPU_CONCURRENCY / f"{mode}-{repetition}-{slot}"
                    outputs.append(stem.with_suffix(".stdout").read_bytes())
                    self.assertIn("Exit status: 0", stem.with_suffix(".time").read_text())
        self.assertEqual(outputs, [expected] * 12)

        with (GPU_CONCURRENCY / "pair-times.csv").open() as stream:
            pairs = list(csv.DictReader(stream))
        serial = [float(row["pair_wall_seconds"]) for row in pairs if row["mode"] == "serial"]
        concurrent = [
            float(row["pair_wall_seconds"]) for row in pairs if row["mode"] == "concurrent"
        ]
        measurements = manifest["measurements"]
        self.assertAlmostEqual(
            statistics.median(serial), measurements["serial_pair_wall_seconds"]["median"], places=6
        )
        self.assertAlmostEqual(
            statistics.median(concurrent),
            measurements["concurrent_pair_wall_seconds"]["median"],
            places=6,
        )
        self.assertAlmostEqual(
            statistics.median(serial) / statistics.median(concurrent),
            measurements["aggregate_throughput_speedup"],
            places=3,
        )

        with (GPU_CONCURRENCY / "all-gpus-before.csv").open() as stream:
            before = list(csv.reader(stream))
        with (GPU_CONCURRENCY / "all-gpus-after.csv").open() as stream:
            after = list(csv.reader(stream))
        gpu0_uuid = manifest["host"]["gpu0"]["uuid"]
        gpu1_uuid = manifest["host"]["gpu1"]["uuid"]
        gpu0_before = next(row for row in before if row[1].strip() == gpu0_uuid)
        gpu0_after = next(row for row in after if row[1].strip() == gpu0_uuid)
        gpu1_before = next(row for row in before if row[1].strip() == gpu1_uuid)
        gpu1_after = next(row for row in after if row[1].strip() == gpu1_uuid)
        self.assertEqual(gpu0_before, gpu0_after)
        self.assertEqual(gpu1_before[2].strip(), "0 MiB")
        self.assertEqual(gpu1_after[2].strip(), "0 MiB")
        self.assertEqual(
            (GPU_CONCURRENCY / "compute-apps-before.csv").read_bytes(),
            (GPU_CONCURRENCY / "compute-apps-after.csv").read_bytes(),
        )

        samples = []
        for line in (GPU_CONCURRENCY / "gpu-dmon.csv").read_text().splitlines():
            if line.startswith(" "):
                columns = line.split()
                samples.append((int(columns[3]), int(columns[4]), int(columns[6]), int(columns[7])))
        self.assertGreaterEqual(len(samples), 6)
        self.assertEqual(
            max(row[0] for row in samples), manifest["gpu1_telemetry"]["sampled_maxima"]["power_w"]
        )
        self.assertLessEqual(
            max(row[0] for row in samples), manifest["gpu1_telemetry"]["configured_power_limit_w"]
        )

    def test_natural_context_cpu_gpu_quality_and_telemetry_match_manifest(self) -> None:
        manifest = json.loads((NATURAL_CONTEXT / "manifest.json").read_text())
        self.assertEqual(manifest["source"]["model_sha256"], self.manifest["model"]["sha256"])
        self.assertEqual(
            manifest["source"]["gpu_binary_sha256"],
            self.manifest["source"]["binary_sha256"]["gpu"],
        )
        prompt_bytes = (NATURAL_CONTEXT / "prompt.txt").read_bytes()
        self.assertEqual(
            hashlib.sha256(prompt_bytes).hexdigest(), manifest["workload"]["prompt_sha256"]
        )
        expected = manifest["workload"]["expected_output"].encode()
        outputs = {}
        measured: dict[str, dict[str, list[float]]] = {}
        for backend in ("cpu", "gpu1"):
            values = []
            rates = {"prefill": [], "decode": []}  # type: ignore[var-annotated]
            for repetition in range(1, 4):
                stem = NATURAL_CONTEXT / f"{backend}-{repetition}"
                log = stem.with_suffix(".stderr").read_text()
                prefill = re.search(r"prefill: (\d+) tok in [\d.]+ ms \(([\d.]+) tok/s\)", log)
                decode = re.search(r"decode : (\d+) tok in [\d.]+ ms \(([\d.]+) tok/s", log)
                self.assertIsNotNone(prefill)
                self.assertIsNotNone(decode)
                assert prefill and decode
                self.assertEqual(int(prefill.group(1)), manifest["workload"]["prompt_tokens"])
                self.assertEqual(int(decode.group(1)), 7)
                rates["prefill"].append(float(prefill.group(2)))
                rates["decode"].append(float(decode.group(2)))
                self.assertIn("Exit status: 0", stem.with_suffix(".time").read_text())
                output = stem.with_suffix(".stdout").read_bytes()
                self.assertEqual(output, expected)
                values.append(output)
            outputs[backend] = values
            measured[backend] = rates
        self.assertEqual(outputs["cpu"], outputs["gpu1"])
        for backend, rates in measured.items():
            for metric, samples in rates.items():
                expected_rate = manifest["measurements"][backend][
                    f"median_{metric}_tokens_per_second"
                ]
                self.assertAlmostEqual(statistics.median(samples), expected_rate, places=2)

        with (NATURAL_CONTEXT / "all-gpus-before.csv").open() as stream:
            before = list(csv.reader(stream))
        with (NATURAL_CONTEXT / "all-gpus-after.csv").open() as stream:
            after = list(csv.reader(stream))
        gpu0_uuid = manifest["host"]["gpu0_uuid"]
        gpu1_uuid = manifest["host"]["gpu1_uuid"]
        row0_before = next(row for row in before if row[1].strip() == gpu0_uuid)
        row0_after = next(row for row in after if row[1].strip() == gpu0_uuid)
        row1_before = next(row for row in before if row[1].strip() == gpu1_uuid)
        row1_after = next(row for row in after if row[1].strip() == gpu1_uuid)
        self.assertEqual(row0_before[2].strip(), row0_after[2].strip())
        self.assertEqual(row0_before[4].strip(), row0_after[4].strip())
        self.assertEqual(row1_before[2].strip(), "0 MiB")
        self.assertEqual(row1_after[2].strip(), "0 MiB")
        self.assertEqual(
            (NATURAL_CONTEXT / "compute-apps-before.csv").read_bytes(),
            (NATURAL_CONTEXT / "compute-apps-after.csv").read_bytes(),
        )
        dmon_samples = []
        for line in (NATURAL_CONTEXT / "gpu-dmon.csv").read_text().splitlines():
            if line.startswith(" "):
                columns = line.split()
                dmon_samples.append(
                    (int(columns[3]), int(columns[4]), int(columns[6]), int(columns[7]))
                )
        self.assertGreaterEqual(len(dmon_samples), 350)
        maxima = manifest["gpu1_telemetry"]["sampled_maxima"]
        self.assertEqual(max(row[0] for row in dmon_samples), maxima["power_w"])
        self.assertEqual(max(row[1] for row in dmon_samples), maxima["temperature_c"])
        self.assertEqual(max(row[2] for row in dmon_samples), maxima["sm_percent"])
        self.assertEqual(max(row[3] for row in dmon_samples), maxima["memory_utilization_percent"])
        self.assertLessEqual(
            maxima["power_w"],
            manifest["gpu1_telemetry"]["configured_power_limit_w"],
        )


if __name__ == "__main__":
    unittest.main()
