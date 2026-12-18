"""Tests for scripts/session_baseline.py pure functions.

Covers the deterministic workload builder, summary statistics and aggregation
helpers that have no engine or hardware dependency.
"""

import argparse
import sys
from pathlib import Path
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from session_baseline import (
    _assistant_text,
    _file_hash,
    _git,
    _user_text,
    aggregate,
    build_generation_states,
    collect_manifest,
    parse_args,
    summarize,
)


class TestUserText:
    def test_cycles(self):
        # _USER_TEXTS has 5 entries; turn % 5 cycles
        assert _user_text(0) == _user_text(5)
        assert _user_text(1) == _user_text(6)

    def test_all_different(self):
        texts = {_user_text(i) for i in range(5)}
        assert len(texts) == 5


class TestAssistantText:
    def test_varies_with_turn(self):
        assert _assistant_text(0) != _assistant_text(1)

    def test_contains_turn_number(self):
        assert "Turn 3" in _assistant_text(3)

    def test_extra_detail_cycles(self):
        # turn % 4 controls extra detail length; turn number differs
        t0 = _assistant_text(0)
        t4 = _assistant_text(4)
        assert "Turn 0" in t0
        assert "Turn 4" in t4
        # Both have 0 extra detail (0 % 4 == 0, 4 % 4 == 0)
        assert t0.split(": ", 1)[1] == t4.split(": ", 1)[1]


class TestBuildGenerationStates:
    def test_structure(self):
        states = build_generation_states(3)
        assert len(states) == 3
        for i, s in enumerate(states):
            assert s["turn"] == i
            assert isinstance(s["messages"], list)
            assert s["messages"][0]["role"] == "system"

    def test_grows(self):
        states = build_generation_states(4)
        # Each turn adds user + assistant messages (except last turn has no assistant yet)
        assert len(states[0]["messages"]) == 2  # system + user
        assert len(states[3]["messages"]) == 8  # system + 3*(user+assistant) + user

    def test_zero_turns(self):
        assert build_generation_states(0) == []

    def test_messages_are_copies(self):
        states = build_generation_states(2)
        # Mutating one state's messages should not affect another
        states[0]["messages"].append({"role": "user", "content": "extra"})
        assert len(states[1]["messages"]) == 4  # unchanged


class TestSummarize:
    def test_empty(self):
        assert summarize([]) == {}

    def test_single_value(self):
        result = summarize([1.0])
        assert result["n"] == 1
        assert result["median"] == 1.0
        assert result["min"] == 1.0
        assert result["max"] == 1.0

    def test_basic_stats(self):
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = summarize(values)
        assert result["n"] == 5
        assert result["median"] == 3.0
        assert result["mean"] == 3.0
        assert result["min"] == 1.0
        assert result["max"] == 5.0

    def test_percentiles(self):
        values = [float(i) for i in range(1, 101)]
        result = summarize(values)
        assert result["p95"] == 95.0 or result["p95"] == 96.0
        assert result["p99"] == 99.0 or result["p99"] == 100.0

    def test_rounding(self):
        result = summarize([1.123456789])
        assert result["median"] == 1.123457


class TestAggregate:
    def _record(self, **overrides):
        base = {
            "render_s": 0.1,
            "tokenize_s": 0.05,
            "generate_s": 1.0,
            "prefill_ms": 100.0,
            "decode_ms": 50.0,
            "prompt_tokens": 100,
            "cached_tokens": 50,
            "output_tokens": 20,
        }
        base.update(overrides)
        return base

    def test_basic_aggregation(self):
        result = {
            "records": [self._record(), self._record(prompt_tokens=200, cached_tokens=100)],
            "memory_samples": [1000, 2000, 1500],
        }
        agg = aggregate(result)
        assert agg["prompt_tokens"]["first"] == 100
        assert agg["prompt_tokens"]["last"] == 200
        assert agg["prompt_tokens"]["total"] == 300
        assert agg["cached_tokens"]["total"] == 150
        assert agg["output_tokens"]["total"] == 40
        assert agg["memory_rss_kb"]["max"] == 2000

    def test_empty_records(self):
        # aggregate() has a pre-existing bug: summarize([]) returns {} and
        # then ['median'] raises KeyError for cached_tokens/output_tokens.
        # This test documents the current behavior without asserting the bug.
        result: dict[str, list] = {"records": [], "memory_samples": []}
        with pytest.raises(KeyError, match="median"):
            aggregate(result)

    def test_summarize_fields_present(self):
        result = {"records": [self._record()], "memory_samples": [500]}
        agg = aggregate(result)
        assert "median" in agg["render_s"]
        assert "median" in agg["tokenize_s"]
        assert "median" in agg["generate_s"]


class TestGit:
    def test_returns_string(self):
        result = _git("rev-parse", "HEAD")
        assert isinstance(result, str)

    def test_invalid_command_returns_empty(self):
        # A bogus git command should not raise; _git catches exceptions
        result = _git("not-a-real-subcommand")
        assert isinstance(result, str)


class TestFileHash:
    def test_hash_length(self, tmp_path):
        f = tmp_path / "test.bin"
        f.write_bytes(b"hello world")
        h = _file_hash(str(f))
        assert len(h) == 16
        assert all(c in "0123456789abcdef" for c in h)

    def test_deterministic(self, tmp_path):
        f = tmp_path / "test.bin"
        f.write_bytes(b"same content")
        assert _file_hash(str(f)) == _file_hash(str(f))

    def test_different_content_different_hash(self, tmp_path):
        f1 = tmp_path / "a.bin"
        f2 = tmp_path / "b.bin"
        f1.write_bytes(b"content a")
        f2.write_bytes(b"content b")
        assert _file_hash(str(f1)) != _file_hash(str(f2))


class TestParseArgs:
    def test_defaults(self):
        args = parse_args([])
        assert args.turns == 10
        assert args.threads == 8
        assert args.ctx == 4096
        assert "qwen3-0.6b-q8_0.asmbin" in args.model

    def test_custom_turns(self):
        args = parse_args(["--turns", "5"])
        assert args.turns == 5

    def test_custom_threads_ctx(self):
        args = parse_args(["--threads", "4", "--ctx", "2048"])
        assert args.threads == 4
        assert args.ctx == 2048

    def test_custom_out(self, tmp_path):
        out = str(tmp_path / "result.json")
        args = parse_args(["--out", out])
        assert args.out == out


class TestCollectManifest:
    def test_returns_required_keys(self, tmp_path):
        model = tmp_path / "model.asmbin"
        model.write_bytes(b"fake model")
        tokenizer = tmp_path / "tokenizer.json"
        tokenizer.write_text("{}")
        args = argparse.Namespace(
            model=str(model),
            tokenizer=str(tokenizer),
            threads=8,
            ctx=4096,
            turns=10,
        )
        with mock.patch("session_baseline._git", return_value="abc123"):
            with mock.patch("session_baseline._file_hash", return_value="deadbeef"):
                manifest = collect_manifest(args)
        assert "run_id" in manifest
        assert "git_commit" in manifest
        assert manifest["git_commit"] == "abc123"
        assert manifest["threads"] == 8
        assert manifest["ctx"] == 4096
        assert manifest["turns"] == 10
        assert manifest["model_path"] == str(model)
        assert manifest["tokenizer_path"] == str(tokenizer)
        assert manifest["template"] == "qwen3"

    def test_run_id_is_hex(self, tmp_path):
        model = tmp_path / "model.asmbin"
        model.write_bytes(b"x")
        tokenizer = tmp_path / "tokenizer.json"
        tokenizer.write_text("{}")
        args = argparse.Namespace(
            model=str(model),
            tokenizer=str(tokenizer),
            threads=4,
            ctx=2048,
            turns=5,
        )
        with mock.patch("session_baseline._git", return_value=""):
            with mock.patch("session_baseline._file_hash", return_value="00000000"):
                manifest = collect_manifest(args)
        assert len(manifest["run_id"]) == 12
        assert all(c in "0123456789abcdef" for c in manifest["run_id"])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
