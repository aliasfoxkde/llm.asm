#!/usr/bin/env python3
"""Deterministic tests for the local MMLU-Pro pilot scorer."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from run_mmlu_pro_cpu_pilot import (
    bootstrap_difference,
    comparison,
    load_items,
    load_saved_records,
    parse_answer,
    prompt_for,
    request_completion,
    sha256_file,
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

    def test_rejects_reasoning_and_multiple_letters(self) -> None:
        for text in ("The answer is A", "A because ...", "AB", "a", "", "Answer: AA"):
            with self.subTest(text=text):
                self.assertIsNone(parse_answer(text))

    def test_request_uses_declared_completion_cap(self) -> None:
        with patch("run_mmlu_pro_cpu_pilot.http_json", return_value={}) as mocked:
            response, _, error = request_completion("http://localhost", "Q?", 512)
        self.assertEqual(response, {})
        self.assertIsNone(error)
        self.assertEqual(mocked.call_args.args[1]["max_tokens"], 512)

    def test_prompt_contains_only_supplied_choices(self) -> None:
        prompt = prompt_for(
            {"question": "Pick", "options": ["one", "two", "three", "four"]}
        )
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
        self.assertEqual(
            (result["left_wins"], result["right_wins"], result["ties"]), (1, 1, 1)
        )
        self.assertEqual(result["mcnemar_exact_two_sided_p"], 1.0)
        values = [True, False, True]
        self.assertEqual(
            bootstrap_difference(values, [False, True, True]),
            bootstrap_difference(values, [False, True, True]),
        )


if __name__ == "__main__":
    unittest.main()
