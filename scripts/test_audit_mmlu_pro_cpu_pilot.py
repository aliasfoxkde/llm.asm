#!/usr/bin/env python3
"""Behavior tests for the read-only MMLU-Pro response auditor."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from audit_mmlu_pro_cpu_pilot import (
    PINNED_ARM_ORDER,
    PINNED_ARTIFACT_BASENAME_SHA256,
    PINNED_SERVER_SHA256,
    audit_response_bytes,
    audit_run,
    main,
)
from run_mmlu_pro_cpu_pilot import (
    ARM_IDS,
    ARTIFACT_SHA256,
    SOURCE_REVISION,
    prompt_for,
    run_settings,
    sha256_file,
)


class AuditResponseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.item = {
            "id": 17,
            "question": "Pick one",
            "options": ["one", "two", "three", "four"],
            "answer": "B",
        }
        self.arm = "qwen4_iq3_xxs_base"
        self.record = {
            "arm": self.arm,
            "id": self.item["id"],
            "prompt": prompt_for(self.item),
            "gold": self.item["answer"],
            "prediction": "B",
            "correct": True,
            "valid": True,
            "request_error": None,
            "raw_response": {"choices": [{"finish_reason": "stop"}]},
        }

    def encode(self, record: dict[str, object]) -> bytes:
        return (json.dumps(record, sort_keys=True) + "\n").encode()

    def test_complete_valid_response_passes_integrity_without_scoring(self) -> None:
        result = audit_response_bytes(
            self.encode(self.record), self.arm, [self.item], "responses.jsonl"
        )

        self.assertEqual(result["rows"], 1)
        self.assertTrue(result["all_rows_valid"])
        self.assertTrue(result["snapshot_complete"])
        self.assertIsNone(result["error"])

    def test_incomplete_trailing_write_is_reported_but_not_parsed(self) -> None:
        raw = self.encode(self.record) + b'{"arm":"unfinished'

        result = audit_response_bytes(raw, self.arm, [self.item], "responses.jsonl")

        self.assertEqual(result["rows"], 1)
        self.assertTrue(result["all_rows_valid"])
        self.assertFalse(result["snapshot_complete"])
        self.assertGreater(result["trailing_bytes"], 0)

    def test_unavailable_answer_or_nonstop_response_fails_integrity(self) -> None:
        bad = dict(self.record, prediction="E", correct=False)
        bad["raw_response"] = {"choices": [{"finish_reason": "length"}]}

        result = audit_response_bytes(
            self.encode(bad), self.arm, [self.item], "responses.jsonl"
        )

        self.assertEqual(result["rows"], 1)
        self.assertFalse(result["all_rows_valid"])
        self.assertIsNotNone(result["error"])

    def test_duplicate_or_mismatched_saved_row_fails_integrity(self) -> None:
        duplicate = self.encode(self.record) + self.encode(self.record)

        result = audit_response_bytes(
            duplicate, self.arm, [self.item], "responses.jsonl"
        )

        self.assertFalse(result["all_rows_valid"])
        self.assertIn("duplicate", result["error"])


class AuditRunTests(unittest.TestCase):
    def test_running_manifest_is_audited_without_a_score(self) -> None:
        items = [
            {
                "id": index,
                "question": f"Question {index}",
                "options": ["a", "b", "c", "d"],
                "answer": "A",
            }
            for index in range(100)
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset.json"
            dataset.write_text(json.dumps({"items": items}), encoding="utf-8")
            dataset_hash = sha256_file(dataset)
            runner_path = Path(__file__).with_name("run_mmlu_pro_cpu_pilot.py")
            manifest = {
                "format": "p0-19b-cpu-mmlu-pro-run-v1",
                "status": "running",
                "dataset_sha256": dataset_hash,
                "runner_sha256": sha256_file(runner_path),
                "server_sha256": PINNED_SERVER_SHA256,
                "artifact_sha256": {
                    f"/model/{name}": digest
                    for name, digest in PINNED_ARTIFACT_BASENAME_SHA256.items()
                },
                "source_revision": SOURCE_REVISION,
                "items": 100,
                "cpu_affinity": "0-5",
                "cuda_visible_devices": "empty",
                "settings": run_settings(4096, 8192),
                "arm_order": list(PINNED_ARM_ORDER),
                "arm_order_seed": 42,
                "pilot_pid": 123,
            }
            output = root / "output"
            arm_dir = output / ARM_IDS[0]
            arm_dir.mkdir(parents=True)
            (output / "run_manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            record = {
                "arm": ARM_IDS[0],
                "id": items[0]["id"],
                "prompt": prompt_for(items[0]),
                "gold": "A",
                "prediction": "A",
                "correct": True,
                "valid": True,
                "request_error": None,
                "raw_response": {"choices": [{"finish_reason": "stop"}]},
            }
            (arm_dir / "responses.jsonl").write_text(
                json.dumps(record) + "\n", encoding="utf-8"
            )

            with patch("audit_mmlu_pro_cpu_pilot.PINNED_DATASET_SHA256", dataset_hash):
                result = audit_run(output, dataset, runner_path)
                with contextlib.redirect_stdout(io.StringIO()):
                    require_complete_exit = main(
                        [
                            "--dataset",
                            str(dataset),
                            "--output",
                            str(output),
                            "--runner",
                            str(runner_path),
                            "--require-complete",
                        ]
                    )
                artifact_paths = list(manifest["artifact_sha256"])
                misbound = dict(manifest["artifact_sha256"])
                first, second = artifact_paths[:2]
                misbound[first], misbound[second] = misbound[second], misbound[first]
                manifest["artifact_sha256"] = misbound
                (output / "run_manifest.json").write_text(
                    json.dumps(manifest), encoding="utf-8"
                )
                with self.assertRaisesRegex(ValueError, "artifact hashes"):
                    audit_run(output, dataset, runner_path)

                manifest["artifact_sha256"]["/model/unexpected.gguf"] = next(
                    iter(ARTIFACT_SHA256.values())
                )
                (output / "run_manifest.json").write_text(
                    json.dumps(manifest), encoding="utf-8"
                )
                with self.assertRaisesRegex(ValueError, "artifact hashes"):
                    audit_run(output, dataset, runner_path)

                manifest["artifact_sha256"] = {
                    f"/model/{name}": digest
                    for name, digest in PINNED_ARTIFACT_BASENAME_SHA256.items()
                }
                manifest["server_sha256"] = "0" * 64
                (output / "run_manifest.json").write_text(
                    json.dumps(manifest), encoding="utf-8"
                )
                with self.assertRaisesRegex(ValueError, "server hash"):
                    audit_run(output, dataset, runner_path)

                manifest["server_sha256"] = PINNED_SERVER_SHA256
                manifest["arm_order"] = list(reversed(PINNED_ARM_ORDER))
                (output / "run_manifest.json").write_text(
                    json.dumps(manifest), encoding="utf-8"
                )
                with self.assertRaisesRegex(ValueError, "arm order"):
                    audit_run(output, dataset, runner_path)

                manifest["arm_order"] = list(PINNED_ARM_ORDER)
                (output / "run_manifest.json").write_text(
                    json.dumps(manifest), encoding="utf-8"
                )
                (output / "run_manifest.json").write_text(
                    json.dumps(manifest), encoding="utf-8"
                )

                altered_runner = root / "altered_runner.py"
                altered_runner.write_bytes(runner_path.read_bytes() + b"\n# changed\n")
                with self.assertRaisesRegex(ValueError, "runner hash"):
                    audit_run(output, dataset, altered_runner)

        self.assertEqual(result["status"], "running")
        self.assertTrue(result["integrity_ok"])
        self.assertFalse(result["complete"])
        self.assertFalse(result["scored"])
        self.assertIsNone(result["aggregate"])
        self.assertEqual(result["arms"][ARM_IDS[0]]["rows"], 1)
        self.assertEqual(require_complete_exit, 1)


if __name__ == "__main__":
    unittest.main()
