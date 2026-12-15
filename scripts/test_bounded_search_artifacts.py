#!/usr/bin/env python3
"""Round-trip, provenance and raw-log integrity tests for search artifacts."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from bounded_search_artifacts import (  # noqa: E402
    SearchArtifactError,
    main,
    persist_search_result,
    reuse_search_artifact,
    verify_search_artifact,
)


class BoundedSearchArtifactTests(unittest.TestCase):
    logs: dict[str, Any]
    result: dict[str, Any]
    result_path: Any
    root: Path
    run_dir: Any
    store: Any
    temp: Any

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.run_dir = self.root / "source-run"
        self.run_dir.mkdir()
        self.store = self.root / "store"
        self.logs: dict[tuple[str, int], bytes] = {
            ("one", 0): b"candidate one repeat zero\n",  # type: ignore[dict-item]
            ("one", 1): b"candidate one repeat one\n",  # type: ignore[dict-item]
            ("two", 0): b"candidate two repeat zero\n",  # type: ignore[dict-item]
            ("two", 1): b"candidate two repeat one\n",  # type: ignore[dict-item]
        }
        measurements: dict[str, list[dict]] = {"one": [], "two": []}
        observations = []
        for key, content in self.logs.items():
            candidate_id, repeat = cast("tuple[str, int]", key)
            path = self.run_dir / f"{candidate_id}-{repeat}.log"
            path.write_bytes(content)
            score = (10.0 if candidate_id == "one" else 11.0) + repeat * 0.1
            measurements[candidate_id].append(
                {
                    "log": path.name,
                    "repeat_index": repeat,
                    "valid": True,
                    "prefill_tokens_per_second": score,
                    "decode_tokens_per_second": score,
                }
            )
            observations.append(
                {
                    "candidate_id": candidate_id,
                    "repeat_index": repeat,
                    "elapsed_seconds": 1.0,
                    "score": score,
                    "valid": True,
                }
            )
        self.result = {
            "schema": "llm.asm.bounded-cpu-search-v1",
            "status": "complete",
            "captured_at_utc": "2026-12-09T00:00:00Z",
            "source_commit": "abcdef0123456789",
            "search_tool_sha256": "a" * 64,
            "cpu_binary_sha256": "b" * 64,
            "model_sha256": "c" * 64,
            "model_fingerprint_sha256": "d" * 64,
            "hardware_sha256": "e" * 64,
            "budget_seconds": 20.0,
            "elapsed_seconds": 4.0,
            "policy": {"top_k": 1, "near_best_fraction": 0.1},
            "probe": {"prompt_token_ids": [1, 2], "context_tokens": 16},
            "limits": [],
            "candidates": [
                {
                    "candidate_id": "one",
                    "stage": 0,
                    "threads": 1,
                    "estimated_seconds": 1.0,
                    "preflight": {"status": "eligible", "rejection_reasons": []},
                    "measurements": measurements["one"],
                    "failures": [],
                },
                {
                    "candidate_id": "two",
                    "stage": 0,
                    "threads": 2,
                    "estimated_seconds": 1.0,
                    "preflight": {"status": "eligible", "rejection_reasons": []},
                    "measurements": measurements["two"],
                    "failures": [],
                },
            ],
            "observations": observations,
            "best_candidate_id": "two",
            "near_best_candidate_ids": ["two", "one"],
        }
        self.result_path = self.run_dir / "search.json"
        self.result_path.write_text(json.dumps(self.result))

    def test_persist_verify_and_reuse_without_probe_execution(self) -> None:
        artifact = persist_search_result(self.result_path, self.store)
        manifest, stored = verify_search_artifact(artifact)
        self.assertEqual(stored["best_candidate_id"], "two")
        self.assertEqual(
            [item["candidate_id"] for item in manifest["profile_summary"]["alternates"]],
            ["one"],
        )
        self.assertEqual(
            manifest["profile_summary"]["best"]["measurement_summary"]["confidence"],
            "low",
        )
        self.assertTrue(stored["candidates"][0]["measurements"][0]["log"].startswith("raw/"))

        evaluator_calls: list[str] = []
        output = self.root / "reused-run"
        result = reuse_search_artifact(
            self.store,
            manifest["artifact_id"],
            output,
            {
                "hardware_sha256": "e" * 64,
                "model_sha256": "c" * 64,
                "source_commit": "abcdef0123456789",
            },
        )
        self.assertEqual(result["status"], "reused")
        self.assertEqual(result["probes_replayed"], 0)
        self.assertEqual(evaluator_calls, [])
        restored = json.loads((output / "result.json").read_text())
        for candidate in restored["candidates"]:
            for measurement in candidate["measurements"]:
                relative = measurement["log"]
                self.assertEqual(
                    (output / relative).read_bytes(),
                    self.logs[(candidate["candidate_id"], measurement["repeat_index"])],  # type: ignore[index]
                )

    def test_persist_is_idempotent_for_same_source_result(self) -> None:
        first = persist_search_result(self.result_path, self.store)
        second = persist_search_result(self.result_path, self.store)
        self.assertEqual(first, second)

    def test_tampered_raw_log_is_rejected(self) -> None:
        artifact = persist_search_result(self.result_path, self.store)
        raw = next((artifact / "raw").iterdir())
        raw.write_bytes(b"tampered\n")
        with self.assertRaisesRegex(SearchArtifactError, "artifact_raw_log_sha256_mismatch"):
            verify_search_artifact(artifact)

    def test_tampered_result_and_manifest_are_rejected(self) -> None:
        artifact = persist_search_result(self.result_path, self.store)
        result_path = artifact / "result.json"
        result = json.loads(result_path.read_text())
        result["candidates"][0]["threads"] = 99
        result_path.write_text(json.dumps(result))
        with self.assertRaisesRegex(SearchArtifactError, "artifact_result_sha256_mismatch"):
            verify_search_artifact(artifact)

        artifact = persist_search_result(self.result_path, self.root / "second-store")
        manifest_path = artifact / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["search_identity"]["hardware_sha256"] = "f" * 64
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(SearchArtifactError, "artifact_manifest_sha256_mismatch"):
            verify_search_artifact(artifact)

    def test_search_identity_separates_runtime_configuration(self) -> None:
        first = persist_search_result(self.result_path, self.store)
        changed = dict(self.result)
        changed["probe"] = {**changed["probe"], "context_tokens": 32}
        changed_path = self.run_dir / "search-context-32.json"
        changed_path.write_text(json.dumps(changed))
        second = persist_search_result(changed_path, self.store)
        self.assertNotEqual(first.parent.name, second.parent.name)

    def test_missing_raw_log_and_missing_best_are_rejected(self) -> None:
        missing = dict(self.result)
        missing["candidates"] = [dict(row) for row in self.result["candidates"]]
        missing["candidates"][0]["measurements"] = [
            dict(item) for item in missing["candidates"][0]["measurements"]
        ]
        missing["candidates"][0]["measurements"][0]["log"] = "missing.log"
        path = self.run_dir / "search-missing-log.json"
        path.write_text(json.dumps(missing))
        with self.assertRaisesRegex(
            SearchArtifactError, "measurement_raw_log_missing_or_outside_run"
        ):
            persist_search_result(path, self.store)

        no_best = dict(self.result)
        no_best.pop("best_candidate_id")
        no_best["near_best_candidate_ids"] = []
        path = self.run_dir / "search-no-best.json"
        path.write_text(json.dumps(no_best))
        with self.assertRaisesRegex(SearchArtifactError, "best_and_near_best_candidates_required"):
            persist_search_result(path, self.store)

    def test_cli_persist_verify_reuse_round_trip_and_identity_guard(self) -> None:
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            self.assertEqual(
                main(
                    [
                        "persist",
                        "--result",
                        str(self.result_path),
                        "--store-root",
                        str(self.store),
                    ]
                ),
                0,
            )
        persisted = json.loads(stdout.getvalue())
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["verify", "--artifact", persisted["artifact"]]), 0)
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(
                main(
                    [
                        "reuse",
                        "--store-root",
                        str(self.store),
                        "--artifact-id",
                        persisted["artifact_id"],
                        "--output",
                        str(self.root / "cli-reused"),
                        "--hardware-sha256",
                        "0" * 64,
                    ]
                ),
                2,
            )


if __name__ == "__main__":
    unittest.main()
