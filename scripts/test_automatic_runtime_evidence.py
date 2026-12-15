#!/usr/bin/env python3
"""Validate the archived T5500 P5.3d Automatic workflow evidence."""

from __future__ import annotations

import csv
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/history/evidence/2026-12-08-p5-3d-automatic-runtime"
GPU0_UUID = "GPU-cdc2564a-ac60-dcd0-0664-580086167182"
GPU1_UUID = "GPU-027a17b6-6c89-5218-6011-b90f4980362d"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def read_gpu_snapshot(path: Path) -> dict[str, list[str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.reader(stream, skipinitialspace=True))
    return {row[1].strip(): [value.strip() for value in row] for row in rows if len(row) == 7}


class AutomaticRuntimeEvidenceTests(unittest.TestCase):
    def test_runtime_manifests_validate_against_published_schemas(self) -> None:
        try:
            from jsonschema import Draft202012Validator, FormatChecker
            from referencing import Registry, Resource
        except ImportError:
            self.skipTest("optional jsonschema package is unavailable")
        formats = ROOT / "docs/formats"
        profile_schema = read_json(formats / "calibrated-profile-v1.schema.json")
        calibration_schema = read_json(formats / "first-run-calibration-v1.schema.json")
        recommendation_schema = read_json(formats / "automatic-recommendation-v1.schema.json")
        workflow_schema = read_json(formats / "automatic-runtime-v1.schema.json")
        registry = Registry().with_resource(
            profile_schema["$id"], Resource.from_contents(profile_schema)
        )
        for schema in (profile_schema, calibration_schema, recommendation_schema, workflow_schema):
            Draft202012Validator.check_schema(schema)
        Draft202012Validator(
            calibration_schema, registry=registry, format_checker=FormatChecker()
        ).validate(read_json(EVIDENCE / "final/calibration/calibration.json"))
        Draft202012Validator(profile_schema, format_checker=FormatChecker()).validate(
            read_json(EVIDENCE / "final/calibration/profile.json")
        )
        Draft202012Validator(recommendation_schema, format_checker=FormatChecker()).validate(
            read_json(EVIDENCE / "final/recommendation.json")
        )
        Draft202012Validator(workflow_schema, format_checker=FormatChecker()).validate(
            read_json(EVIDENCE / "final/automatic-result.json")
        )

    def test_all_candidates_are_repeatable_and_cpu_gpu_tokens_match(self) -> None:
        calibration = read_json(EVIDENCE / "final/calibration/calibration.json")
        self.assertEqual(calibration["status"], "complete")
        self.assertTrue(calibration["cross_backend_token_parity"])
        candidates = calibration["candidates"]
        self.assertEqual(len(candidates), 3)
        self.assertTrue(all(candidate["token_sequences_consistent"] for candidate in candidates))
        self.assertEqual(
            len({tuple(candidate["generated_token_ids"]) for candidate in candidates}), 1
        )
        gpu_preflights = calibration["gpu_live_preflights"]
        self.assertEqual(
            [row["stage"] for row in gpu_preflights],
            [
                "before_calibration",
                "before_probe_1",
                "before_probe_2",
                "before_probe_3",
            ],
        )
        self.assertTrue(all(row["device_uuid"] == GPU1_UUID for row in gpu_preflights))
        self.assertTrue(
            all(
                row["power_limit_watts"] == 150 and not row["compute_processes"]
                for row in gpu_preflights
            )
        )

    def test_recommendation_and_execution_are_uuid_pinned_and_successful(self) -> None:
        result = read_json(EVIDENCE / "final/automatic-result.json")
        recommendation = read_json(EVIDENCE / "final/recommendation.json")
        application = read_json(EVIDENCE / "final/application.json")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["application"], "applied")
        self.assertEqual(recommendation["status"], "selected")
        self.assertEqual(recommendation["selected_profile"]["backend"], "cuda-volta")
        self.assertEqual(recommendation["selected_profile"]["device_uuid"], GPU1_UUID)
        self.assertEqual(application["status"], "completed")
        self.assertEqual(application["runtime_exit_code"], 0)
        self.assertEqual(application["runtime_stdout"].strip(), "Two plus two is **four**.")
        self.assertEqual(application["environment"]["CUDA_VISIBLE_DEVICES"], GPU1_UUID)
        self.assertEqual((EVIDENCE / "exit-code-retry2.txt").read_text().strip(), "0")

    def test_gpu0_unchanged_and_gpu1_idle_after_run(self) -> None:
        before = read_gpu_snapshot(EVIDENCE / "gpu-before-retry2.csv")
        after = read_gpu_snapshot(EVIDENCE / "gpu-after-retry2.csv")
        settled = read_gpu_snapshot(EVIDENCE / "gpu-settled-retry2.csv")
        self.assertEqual(before[GPU0_UUID], after[GPU0_UUID])
        self.assertEqual(before[GPU0_UUID][2], "14889 MiB")
        self.assertEqual(before[GPU1_UUID][2], "0 MiB")
        self.assertEqual(settled[GPU1_UUID][2:4], ["0 MiB", "0 %"])
        self.assertEqual(settled[GPU1_UUID][5], "150.00 W")
        self.assertEqual(
            (EVIDENCE / "processes-before-retry2.csv").read_text(),
            (EVIDENCE / "processes-after-retry2.csv").read_text(),
        )
        self.assertIn(
            "GPU-cdc2564a-ac60-dcd0-0664-580086167182, 1164",
            (EVIDENCE / "processes-after-retry2.csv").read_text(),
        )
        self.assertEqual((EVIDENCE / "lock-after-retry2.txt").read_text().strip(), "free")

    def test_sampled_gpu1_power_stayed_below_configured_limit(self) -> None:
        rows = [
            line.split()
            for line in (EVIDENCE / "gpu1-dmon-retry2.txt").read_text().splitlines()
            if line[:1].isspace() and len(line.split()) >= 17
        ]
        self.assertGreater(len(rows), 0)
        self.assertLessEqual(max(int(row[3]) for row in rows), 150)
        self.assertEqual(max(int(row[3]) for row in rows), 55)
        self.assertEqual(max(int(row[4]) for row in rows), 45)


if __name__ == "__main__":
    unittest.main()
