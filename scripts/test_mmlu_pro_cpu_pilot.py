#!/usr/bin/env python3
"""Deterministic tests for the local MMLU-Pro pilot scorer."""

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from run_mmlu_pro_cpu_pilot import (
    bootstrap_difference,
    cap_probe_passes,
    comparison,
    grammar_for_option_count,
    load_items,
    load_saved_records,
    parse_answer,
    parse_args,
    prediction_is_available,
    prompt_for,
    request_completion,
    run_settings,
    sha256_file,
    validate_resume_manifest,
    wilson_interval,
)


class AnswerParserTests(unittest.TestCase):
    def test_accepts_only_complete_answer_forms(self) -> None:
        for text, expected in (
            ("A", "A"),
            ("Answer: J", "J"),
            ("B.", "B"),
            ("C!", "C"),
        ):
            with self.subTest(text=text):
                self.assertEqual(parse_answer(text), expected)

    def test_output_grammar_limits_answers_to_available_options(self) -> None:
        self.assertEqual(grammar_for_option_count(4), "root ::= [A-D]")
        self.assertEqual(grammar_for_option_count(10), "root ::= [A-J]")
        for count in (0, 3, 11):
            with self.subTest(count=count), self.assertRaises(ValueError):
                grammar_for_option_count(count)

    def test_prediction_must_name_an_available_option(self) -> None:
        self.assertTrue(prediction_is_available("D", 4))
        self.assertFalse(prediction_is_available("E", 4))
        self.assertFalse(prediction_is_available(None, 4))

    def test_cap_probe_requires_normal_stop_and_valid_prediction(self) -> None:
        self.assertTrue(cap_probe_passes({"valid": True, "finish_reason": "stop"}))
        self.assertFalse(cap_probe_passes({"valid": True, "finish_reason": "length"}))
        self.assertFalse(cap_probe_passes({"valid": False, "finish_reason": "stop"}))

    def test_rejects_reasoning_and_multiple_letters(self) -> None:
        for text in ("The answer is A", "A because ...", "AB", "a", "", "Answer: AA"):
            with self.subTest(text=text):
                self.assertIsNone(parse_answer(text))


class ResumeManifestTests(unittest.TestCase):
    expected_pins: dict[str, Any]
    manifest: dict[str, Any]

    def setUp(self) -> None:
        self.expected_pins = {
            "format": "p0-19b-cpu-mmlu-pro-run-v1",
            "dataset_sha256": "dataset-hash",
            "server_sha256": "server-hash",
            "artifact_sha256": {"model": "model-hash"},
            "arm_order": ["model-a", "model-b"],
            "items": 100,
            "arm_order_seed": 42,
            "source_revision": "source-revision",
            "cpu_affinity": "0-5",
            "cuda_visible_devices": "empty",
            "settings": {"max_tokens": 2048},
        }
        self.manifest = {**self.expected_pins, "status": "running"}

    def test_resume_accepts_complete_matching_manifest(self) -> None:
        validate_resume_manifest(self.manifest, self.expected_pins)

    def test_resume_rejects_missing_or_changed_pins(self) -> None:
        missing_pin = dict(self.manifest)
        del missing_pin["server_sha256"]
        with self.assertRaisesRegex(ValueError, "missing required pin server_sha256"):
            validate_resume_manifest(missing_pin, self.expected_pins)

        changed_settings = {**self.manifest, "settings": {"max_tokens": 512}}
        with self.assertRaisesRegex(ValueError, "resume pin mismatch for settings"):
            validate_resume_manifest(changed_settings, self.expected_pins)

    def test_resume_rejects_completed_runs(self) -> None:
        completed = {**self.manifest, "status": "complete"}
        with self.assertRaisesRegex(ValueError, "status 'running'"):
            validate_resume_manifest(completed, self.expected_pins)

    def test_v6_unconstrained_run_cannot_resume_as_v7(self) -> None:
        old_settings = run_settings(4096, 8192)
        old_settings.pop("output_grammar")
        old_manifest = {**self.manifest, "settings": old_settings}
        new_pins = {
            **self.expected_pins,
            "settings": run_settings(4096, 8192),
        }
        with self.assertRaisesRegex(ValueError, "pin mismatch for settings"):
            validate_resume_manifest(old_manifest, new_pins)


class RunnerConfigurationTests(unittest.TestCase):
    def test_default_completion_cap_and_context_are_pinned(self) -> None:
        args = parse_args(
            ["--dataset", "dataset.json", "--server", "llama-server", "--output", "out"]
        )
        self.assertEqual(args.max_tokens, 4096)
        self.assertEqual(args.context, 8192)
        settings = run_settings(args.max_tokens, args.context)
        self.assertEqual(settings["context"], 8192)
        self.assertEqual(settings["request_timeout_seconds"], 3600)
        self.assertEqual(
            settings["reasoning_effort_by_arm"],
            {
                "qwen4_iq3_xxs_base": "off",
                "qwen4_iq3_xxs_pi_agent_v2": "off",
                "inkling_iq3_s_base": "none",
            },
        )
        self.assertEqual(
            settings["output_grammar"], "root ::= [A-{last_available_option}] per item"
        )

    def test_request_uses_declared_completion_cap(self) -> None:
        with patch("run_mmlu_pro_cpu_pilot.http_json", return_value={}) as mocked:
            response, _, error = request_completion(
                "http://localhost", "Q?", 4096, "off", "root ::= [A-D]"
            )
        self.assertEqual(response, {})
        self.assertIsNone(error)
        self.assertEqual(mocked.call_args.args[1]["max_tokens"], 4096)
        self.assertEqual(mocked.call_args.args[1]["reasoning_effort"], "off")
        self.assertEqual(mocked.call_args.args[1]["grammar"], "root ::= [A-D]")
        self.assertEqual(mocked.call_args.kwargs["timeout"], 3600)

    def test_single_item_cap_probe_requires_explicit_arm_and_id(self) -> None:
        args = parse_args(
            [
                "--dataset",
                "dataset.json",
                "--server",
                "llama-server",
                "--output",
                "out",
                "--probe-id",
                "8533",
                "--probe-arm",
                "qwen4_iq3_xxs_pi_agent_v2",
            ]
        )
        self.assertEqual(args.probe_id, 8533)
        self.assertEqual(args.probe_arm, "qwen4_iq3_xxs_pi_agent_v2")

    def test_reasoning_mode_preflight_is_explicit(self) -> None:
        args = parse_args(
            [
                "--dataset",
                "dataset.json",
                "--server",
                "llama-server",
                "--output",
                "out",
                "--preflight-all-arms",
            ]
        )
        self.assertTrue(args.preflight_all_arms)
        self.assertIsNone(args.probe_id)

    def test_prompt_contains_only_supplied_choices(self) -> None:
        prompt = prompt_for({"question": "Pick", "options": ["one", "two", "three", "four"]})
        self.assertIn("D. four", prompt)
        self.assertNotIn("E.", prompt)

    def test_dataset_loader_checks_hash_and_unique_item_shape(self) -> None:
        items = [
            {
                "id": index,
                "category": "test",
                "question": "Pick one",
                "options": ["a", "b", "c", "d"],
                "answer": "A",
            }
            for index in range(100)
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "items.json"
            path.write_text(json.dumps({"items": items}), encoding="utf-8")
            self.assertEqual(load_items(path, sha256_file(path)), items)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_items(path, "0" * 64)

    def test_resume_loader_accepts_matching_saved_records_and_rejects_duplicates(
        self,
    ) -> None:
        items = [
            {
                "id": index,
                "category": "test",
                "question": "Pick one",
                "options": ["a", "b", "c", "d"],
                "answer": "A",
            }
            for index in range(100)
        ]
        item = items[0]
        record = {
            "arm": "test-arm",
            "id": item["id"],
            "prompt": prompt_for(item),
            "gold": item["answer"],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "responses.jsonl"
            encoded = json.dumps(record) + "\n"
            path.write_text(encoded, encoding="utf-8")
            self.assertEqual(load_saved_records(path, "test-arm", items), [record])
            path.write_text(encoded + encoded, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_saved_records(path, "test-arm", items)


class StatisticsTests(unittest.TestCase):
    def test_wilson_interval_for_perfect_score(self) -> None:
        low, high = wilson_interval(100, 100)
        self.assertAlmostEqual(low, 0.9630065, places=6)
        self.assertEqual(high, 1.0)

    def test_exact_mcnemar_comparison_and_bootstrap_are_paired(self) -> None:
        left = [
            {"id": 1, "arm": "left", "correct": True},
            {"id": 2, "arm": "left", "correct": False},
            {"id": 3, "arm": "left", "correct": True},
        ]
        right = [
            {"id": 1, "arm": "right", "correct": False},
            {"id": 2, "arm": "right", "correct": True},
            {"id": 3, "arm": "right", "correct": True},
        ]
        result = comparison(left, right)
        self.assertEqual((result["left_wins"], result["right_wins"], result["ties"]), (1, 1, 1))
        self.assertEqual(result["mcnemar_exact_two_sided_p"], 1.0)
        values = [True, False, True]
        self.assertEqual(
            bootstrap_difference(values, [False, True, True]),
            bootstrap_difference(values, [False, True, True]),
        )


if __name__ == "__main__":
    unittest.main()
