"""Tests for scripts/run_mmlu_pro_cpu_pilot.py pure functions.

Covers the deterministic scoring, statistics, parsing and validation helpers
that do not require a running server or model artifacts.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from run_mmlu_pro_cpu_pilot import (
    bootstrap_difference,
    cap_probe_passes,
    completion_fields,
    grammar_for_option_count,
    load_saved_records,
    mcnemar_exact,
    parse_answer,
    percentile,
    prediction_is_available,
    prompt_for,
    run_settings,
    score_arm,
    validate_resume_manifest,
    wilson_interval,
)


class TestRunSettings:
    def test_defaults(self):
        s = run_settings(64)
        assert s["max_tokens"] == 64
        assert s["threads"] == 6
        assert s["temperature"] == 0.0
        assert s["seed"] == 42

    def test_context_override(self):
        s = run_settings(32, context=4096)
        assert s["context"] == 4096


class TestValidateResumeManifest:
    def test_valid_manifest(self):
        manifest = {"status": "running", "arm": "base", "model": "x"}
        validate_resume_manifest(manifest, {"arm": "base", "model": "x"})

    def test_not_running_raises(self):
        with pytest.raises(ValueError, match="status 'running'"):
            validate_resume_manifest({"status": "done"}, {})

    def test_missing_pin_raises(self):
        with pytest.raises(ValueError, match="missing required pin"):
            validate_resume_manifest({"status": "running"}, {"arm": "base"})

    def test_mismatched_pin_raises(self):
        with pytest.raises(ValueError, match="pin mismatch"):
            validate_resume_manifest({"status": "running", "arm": "other"}, {"arm": "base"})


class TestPromptFor:
    def test_format(self):
        item = {"question": "What is 2+2?", "options": ["3", "4", "5", "6"], "answer": "B"}
        p = prompt_for(item)
        assert "Question: What is 2+2?" in p
        assert "A. 3" in p
        assert "D. 6" in p
        assert "Reply with exactly one capital letter" in p


class TestGrammarForOptionCount:
    def test_four_options(self):
        assert grammar_for_option_count(4) == "root ::= [A-D]"

    def test_ten_options(self):
        assert grammar_for_option_count(10) == "root ::= [A-J]"

    def test_too_few_raises(self):
        with pytest.raises(ValueError, match="between 4 and 10"):
            grammar_for_option_count(3)

    def test_too_many_raises(self):
        with pytest.raises(ValueError, match="between 4 and 10"):
            grammar_for_option_count(11)


class TestPredictionIsAvailable:
    def test_valid(self):
        assert prediction_is_available("B", 4) is True

    def test_none(self):
        assert prediction_is_available(None, 4) is False

    def test_out_of_range(self):
        assert prediction_is_available("E", 4) is False


class TestCapProbePasses:
    def test_valid_stop(self):
        assert cap_probe_passes({"valid": True, "finish_reason": "stop"}) is True

    def test_invalid(self):
        assert cap_probe_passes({"valid": False, "finish_reason": "stop"}) is False

    def test_wrong_finish(self):
        assert cap_probe_passes({"valid": True, "finish_reason": "length"}) is False


class TestParseAnswer:
    def test_single_letter(self):
        assert parse_answer("B") == "B"

    def test_with_whitespace(self):
        assert parse_answer("  A  ") == "A"

    def test_with_explanation_rejected(self):
        assert parse_answer("The answer is B") is None

    def test_lowercase_rejected(self):
        assert parse_answer("b") is None


class TestWilsonInterval:
    def test_zero_total(self):
        assert wilson_interval(0, 0) == [0.0, 0.0]

    def test_all_correct(self):
        lo, hi = wilson_interval(10, 10)
        assert 0.0 < lo < 1.0
        assert hi == 1.0 or hi < 1.0 + 1e-9

    def test_half(self):
        lo, hi = wilson_interval(5, 10)
        assert lo < 0.5 < hi

    def test_bounds(self):
        lo, hi = wilson_interval(3, 100)
        assert 0.0 <= lo <= hi <= 1.0


class TestMcnemarExact:
    def test_no_discordant(self):
        assert mcnemar_exact(0, 0) == 1.0

    def test_symmetric(self):
        assert mcnemar_exact(3, 5) == mcnemar_exact(5, 3)

    def test_extreme(self):
        assert mcnemar_exact(10, 0) < 0.01


class TestBootstrapDifference:
    def test_identical(self):
        left = [True] * 20
        right = [True] * 20
        lo, hi = bootstrap_difference(left, right, samples=100)
        assert lo == 0.0
        assert hi == 0.0

    def test_mismatched_length_raises(self):
        with pytest.raises(ValueError, match="equal length"):
            bootstrap_difference([True], [True, False], samples=10)

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="non-empty"):
            bootstrap_difference([], [], samples=10)

    def test_deterministic(self):
        left = [True, False, True, True]
        right = [False, False, True, True]
        a = bootstrap_difference(left, right, seed=1, samples=50)
        b = bootstrap_difference(left, right, seed=1, samples=50)
        assert a == b


class TestPercentile:
    def test_empty(self):
        assert percentile([], 0.5) is None

    def test_median(self):
        assert percentile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.0

    def test_p95(self):
        vals = list(range(1, 101))
        assert percentile([float(v) for v in vals], 0.95) == 95.0


class TestCompletionFields:
    def test_none_result(self):
        assert completion_fields(None) == ("", "", {}, {})

    def test_full_result(self):
        result = {
            "choices": [{"message": {"content": "B", "reasoning_content": "think"}}],
            "usage": {"completion_tokens": 5},
            "timings": {"predicted_ms": 100},
        }
        content, reasoning, usage, timings = completion_fields(result)
        assert content == "B"
        assert reasoning == "think"
        assert usage["completion_tokens"] == 5
        assert timings["predicted_ms"] == 100


class TestScoreArm:
    def _record(self, correct=True, valid=True, category="math", latency=1.0):
        return {
            "id": "1",
            "arm": "base",
            "category": category,
            "correct": correct,
            "valid": valid,
            "latency_seconds": latency,
            "usage": {"completion_tokens": 10, "prompt_tokens": 50},
            "timings": {"prompt_ms": 100, "predicted_ms": 200},
        }

    def test_basic_scoring(self):
        records = [self._record(True), self._record(False)]
        result = score_arm(records)
        assert result["items"] == 2
        assert result["correct"] == 1
        assert result["accuracy"] == 0.5
        assert result["valid_answers"] == 2

    def test_empty_records(self):
        result = score_arm([])
        assert result["items"] == 0
        assert result["accuracy"] == 0.0

    def test_category_accuracy(self):
        records = [
            self._record(True, category="math"),
            self._record(True, category="math"),
            self._record(False, category="science"),
        ]
        result = score_arm(records)
        assert result["category_accuracy"]["math"]["accuracy"] == 1.0
        assert result["category_accuracy"]["science"]["accuracy"] == 0.0

    def test_elapsed_override(self):
        records = [self._record(latency=10.0)]
        result = score_arm(records, elapsed_seconds=5.0)
        assert result["questions_per_second"] == 1.0 / 5.0


class TestLoadSavedRecords:
    def test_missing_file(self, tmp_path):
        assert load_saved_records(tmp_path / "nope.jsonl", "base", []) == []

    def test_valid_records(self, tmp_path):
        items = [{"id": "1", "question": "q", "options": ["a", "b", "c", "d"], "answer": "A"}]
        record = {
            "id": "1",
            "arm": "base",
            "prompt": prompt_for(items[0]),
            "gold": "A",
            "correct": True,
            "valid": True,
            "latency_seconds": 1.0,
            "usage": {},
            "timings": {},
            "category": "math",
        }
        path = tmp_path / "records.jsonl"
        path.write_text(json.dumps(record) + "\n")
        result = load_saved_records(path, "base", items)
        assert len(result) == 1

    def test_duplicate_id_raises(self, tmp_path):
        items = [{"id": "1", "question": "q", "options": ["a", "b", "c", "d"], "answer": "A"}]
        record = {
            "id": "1",
            "arm": "base",
            "prompt": prompt_for(items[0]),
            "gold": "A",
            "correct": True,
            "valid": True,
            "latency_seconds": 1.0,
            "usage": {},
            "timings": {},
            "category": "math",
        }
        path = tmp_path / "records.jsonl"
        path.write_text(json.dumps(record) + "\n" + json.dumps(record) + "\n")
        with pytest.raises(ValueError, match="duplicate"):
            load_saved_records(path, "base", items)

    def test_wrong_arm_raises(self, tmp_path):
        items = [{"id": "1", "question": "q", "options": ["a", "b", "c", "d"], "answer": "A"}]
        record = {
            "id": "1",
            "arm": "other",
            "prompt": prompt_for(items[0]),
            "gold": "A",
            "correct": True,
            "valid": True,
            "latency_seconds": 1.0,
            "usage": {},
            "timings": {},
            "category": "math",
        }
        path = tmp_path / "records.jsonl"
        path.write_text(json.dumps(record) + "\n")
        with pytest.raises(ValueError, match="invalid or duplicate"):
            load_saved_records(path, "base", items)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
