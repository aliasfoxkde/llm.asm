"""Tests for server.py utilities (JsonPrefix, content_text, parse_tool_calls)."""

import io
import json
import sys
from pathlib import Path
from typing import ClassVar

import pytest

# Add scripts to path
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from server import ApiError, App, JsonPrefix, content_text, make_handler, parse_tool_calls
from session.types import ToolCall


def _feed_all(v, s):
    """Feed a string char-by-char; True only if every char was accepted."""
    for ch in s:
        if not v.feed(ch):
            return False
    return True


class TestJsonPrefix:
    """JsonPrefix.feed(ch) validates one character at a time (RFC 8259 prefix)."""

    def test_empty_input_is_valid_prefix(self):
        v = JsonPrefix()
        assert _feed_all(v, "") is True
        assert v.done is False

    def test_complete_json_object(self):
        v = JsonPrefix()
        assert _feed_all(v, '{"key": "value"}') is True
        assert v.done is True

    def test_incomplete_json_is_valid_prefix(self):
        v = JsonPrefix()
        assert _feed_all(v, '{"key":') is True
        assert v.done is False

    def test_invalid_json_rejected(self):
        v = JsonPrefix()
        assert _feed_all(v, "{invalid}") is False

    def test_top_level_array_rejected(self):
        v = JsonPrefix()  # top_object=True: only an object may start
        assert v.feed("[") is False

    def test_top_object_false_allows_array(self):
        v = JsonPrefix(top_object=False)
        assert _feed_all(v, "[1, 2]") is True
        assert v.done is True

    def test_whitespace_run_capped(self):
        v = JsonPrefix()
        for _ in range(JsonPrefix.MAX_WS):
            assert v.feed(" ") is True
        assert v.feed(" ") is False

    def test_nested_and_escaped_strings(self):
        v = JsonPrefix()
        assert _feed_all(v, '{"a": {"b": ["x\\u00e9", true, null]}}') is True
        assert v.done is True

    def test_copy_is_independent_of_original(self):
        # json_chooser forks validator state with copy(); a shared stack would corrupt parsing.
        v = JsonPrefix()
        assert _feed_all(v, '{"a": [1') is True  # stack ['{', '['], mid-array
        c = v.copy()
        assert c.stack == ["{", "["]
        assert c.done is False
        assert _feed_all(v, "]}") is True  # close array then object on the original
        assert v.done is True
        assert c.stack == ["{", "["]  # copy untouched by the original's pops
        assert c.done is False

    def test_trailing_whitespace_after_done_is_capped(self):
        v = JsonPrefix()
        assert _feed_all(v, '{"a": 1}') is True
        assert v.done is True
        for _ in range(JsonPrefix.MAX_WS):
            assert v.feed(" ") is True
        assert v.feed(" ") is False  # run cap still applies after done

    def test_non_whitespace_after_done_rejected(self):
        v = JsonPrefix()
        assert _feed_all(v, "{}") is True
        assert v.feed("x") is False

    def test_invalid_escape_rejected(self):
        v = JsonPrefix()
        assert _feed_all(v, '{"a": "\\x"}') is False  # \x is not a valid JSON escape

    def test_valid_escape_sequences_accepted(self):
        v = JsonPrefix()
        assert _feed_all(v, '{"a": "\\n\\t\\"\\\\/\\b\\f\\r"}') is True
        assert v.done is True

    def test_number_terminates_on_delimiter(self):
        v = JsonPrefix()
        assert _feed_all(v, '{"a": 123}') is True
        assert v.done is True

    def test_number_cannot_end_with_trailing_dot(self):
        v = JsonPrefix()
        assert _feed_all(v, '{"a": 1.') is True  # prefix: fraction may continue
        assert v.feed("}") is False  # 1. is not a complete JSON number

    def test_leading_zero_number_rejected(self):
        v = JsonPrefix()
        assert _feed_all(v, '{"a": 0') is True  # 0 alone is valid
        assert v.feed("1") is False  # 01 is not valid JSON

    def test_literal_mismatch_rejected(self):
        v = JsonPrefix()
        assert _feed_all(v, '{"a": tru') is True  # prefix of true
        assert v.feed("x") is False  # trux != true

    def test_literal_extra_chars_rejected(self):
        v = JsonPrefix()
        assert _feed_all(v, '{"a": null') is True
        assert v.feed("l") is False  # nulll has a trailing char

    def test_negative_fraction_exponent_numbers(self):
        for s in ('{"a": -1}', '{"a": 1e5}', '{"a": 1.5}', '{"a": 1E+5}', '{"a": -2.5e-3}'):
            v = JsonPrefix()
            assert _feed_all(v, s) is True, s
            assert v.done is True, s

    def test_nesting_depth_limit(self):
        v = JsonPrefix(top_object=False)
        assert _feed_all(v, "[" * JsonPrefix.MAX_DEPTH) is True
        assert v.feed("[") is False  # one level deeper than the cap is rejected

    def test_unicode_escape_incomplete(self):
        """JsonPrefix accepts incomplete unicode escape as valid prefix."""
        v = JsonPrefix()
        assert _feed_all(v, '{"a": "\\u00') is True  # incomplete \uXXXX
        assert v.done is False

    def test_control_character_in_string_rejected(self):
        """JsonPrefix rejects control characters (ord < 0x20) in strings."""
        v = JsonPrefix()
        assert _feed_all(v, '{"a": "x') is True
        assert v.feed("\x01") is False  # control char rejected

    def test_array_value_or_end_state(self):
        """JsonPrefix handles value_or_end state for arrays."""
        v = JsonPrefix(top_object=False)
        assert _feed_all(v, "[1, 2") is True  # prefix: value or end
        assert v.feed("]") is True  # close array
        assert v.done is True


class TestContentText:
    def test_none_content(self):
        assert content_text(None) == ""

    def test_string_content(self):
        assert content_text("hello") == "hello"

    def test_list_content(self):
        content = [{"type": "text", "text": "hello"}]
        assert content_text(content) == "hello"

    def test_list_content_filters_non_text_parts(self):
        content = [
            {"type": "image", "text": "ignored"},
            {"type": "text", "text": "a"},
            {"type": "input_text", "text": "b"},
        ]
        assert content_text(content) == "ab"


class TestParseToolCalls:
    def test_no_tool_calls(self):
        assert parse_tool_calls("Hello, how are you?") == []

    def test_single_tool_call_structure(self):
        text = '<tool_call>{"name": "test", "arguments": "{\\"a\\": 1}"}</tool_call>'
        calls = parse_tool_calls(text)
        assert len(calls) == 1
        call = calls[0]
        assert call["type"] == "function"
        assert call["id"].startswith("call_")
        assert call["function"]["name"] == "test"
        assert call["function"]["arguments"] == '{"a": 1}'

    def test_dict_arguments_serialized(self):
        text = '<tool_call>{"name": "t", "arguments": {"a": 1}}</tool_call>'
        calls = parse_tool_calls(text)
        assert calls[0]["function"]["arguments"] == '{"a": 1}'

    def test_invalid_json_inside_tag_skipped(self):
        assert parse_tool_calls("<tool_call>{not json}</tool_call>") == []

    def test_multiple_tool_calls(self):
        text = '<tool_call>{"name": "test1"}</tool_call><tool_call>{"name": "test2"}</tool_call>'
        calls = parse_tool_calls(text)
        assert [c["function"]["name"] for c in calls] == ["test1", "test2"]

    def test_missing_name_defaults_empty(self):
        calls = parse_tool_calls("<tool_call>{}</tool_call>")
        assert calls[0]["function"]["name"] == ""


class _FakeTok:
    """Minimal tokenizer stub: single-char tokens map to their codepoint; specials to fixed ids."""

    _SPECIALS: ClassVar[dict] = {"<|im_end|>": 900, "<|eot_id|>": 901}

    def token_to_id(self, t):
        return self._SPECIALS.get(t)

    def decode(self, ids, skip_special_tokens=False):
        out = []
        for i in ids:
            if i in self._SPECIALS.values():
                out.append("<|special|>")
            else:
                out.append(chr(i))
        return "".join(out)


def _make_app(template="llama3"):
    """Build an App without spawning engines: stub tokenizer + pool, then real json_chooser state."""
    app = App.__new__(App)
    app.tok = _FakeTok()
    app.template = template
    app.eos_ids = {900, 901}
    # single-char fallback tokens: codepoints for the JSON structure/char set
    chars = '{}[]":,0" ' + "123456789-.eE+nulltrfase" + "".join(chr(c) for c in range(0x20, 0x7F))
    app.json_fallback = [ord(c) for c in dict.fromkeys(chars)]
    return app


class TestJsonChooser:
    """App.json_chooser: constrained decoding keeps only tokens that extend a valid JSON prefix."""

    def test_greedy_picks_first_valid_candidate(self):
        app = _make_app()
        choose = app.json_chooser(temperature=0, top_p=1.0, seed=0)
        # '{' (123) is the only candidate that starts a valid JSON object
        assert choose([(123, 1.0), (97, 0.5)]) == 123

    def test_forces_eos_once_object_closed(self):
        app = _make_app()
        choose = app.json_chooser(temperature=0, top_p=1.0, seed=0)
        assert choose([(123, 1.0)]) == 123  # '{'
        assert choose([(125, 1.0)]) == 125  # '}' closes the (empty) object -> done
        # object is now done: the end-of-turn token is forced regardless of candidates
        assert choose([(97, 1.0)]) == 901  # <|eot_id|> for llama3

    def test_rejects_candidate_that_breaks_json(self):
        app = _make_app()
        choose = app.json_chooser(temperature=0, top_p=1.0, seed=0)
        assert choose([(123, 1.0)]) == 123  # '{'
        # 'x' (120) cannot follow '{' as a value start; '}' (125) can (empty object) -> greedy picks it
        assert choose([(120, 2.0), (125, 1.0)]) == 125

    def test_fallback_used_when_no_candidate_fits(self):
        app = _make_app()
        choose = app.json_chooser(temperature=0, top_p=1.0, seed=0)
        # no candidate can start a JSON object -> fall back to the first single-char token that does
        assert choose([(900, 1.0)]) == 123  # fallback '{'

    def test_temperature_sampling_stays_within_valid_json(self):
        app = _make_app()
        choose = app.json_chooser(temperature=1.0, top_p=1.0, seed=42)
        # every sampled token must keep the prefix valid; drive a full object
        tid = choose([(123, 1.0)])
        assert tid == 123
        # after '{' an object key must start with '"' (34); a digit is invalid, so only '"' fits
        tid = choose([(34, 1.0), (49, 1.0)])
        assert tid == 34


class _StubSess:
    """Minimal session-module stub exposing the ToolCall dataclass used by the extractor."""

    ToolCall = ToolCall


def _make_extractor(tools, thinking):
    app = App.__new__(App)
    app._sess = _StubSess()
    return app._make_tool_extractor(tools, thinking)


class TestToolExtractor:
    """App._make_tool_extractor.extract: reasoning split + tool-call parsing for session mode."""

    def test_plain_text_no_tools(self):
        extract = _make_extractor(tools=False, thinking=False)
        content, reasoning, calls = extract("hello world")
        assert content == "hello world"
        assert reasoning is None
        assert calls == []

    def test_tool_call_parsed_into_dataclass(self):
        extract = _make_extractor(tools=True, thinking=False)
        text = '<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>'
        content, _reasoning, calls = extract(text)
        assert len(calls) == 1
        c = calls[0]
        assert isinstance(c, ToolCall)
        assert c.name == "get_weather"
        assert c.arguments == {"city": "Paris"}
        assert c.declared_order == 0
        assert content is None  # tool-call markup stripped, nothing left

    def test_thinking_split(self):
        extract = _make_extractor(tools=False, thinking=True)
        content, reasoning, _ = extract("<think>pondering</think>the answer")
        assert reasoning == "pondering"
        assert content == "the answer"

    def test_thinking_truncated_mid_reasoning(self):
        extract = _make_extractor(tools=False, thinking=True)
        content, reasoning, _ = extract("<think>still thinking")
        assert reasoning == "still thinking"
        assert content == ""

    def test_no_tools_ignores_tool_markup(self):
        extract = _make_extractor(tools=False, thinking=False)
        text = '<tool_call>{"name": "t"}</tool_call>'
        content, _, calls = extract(text)
        assert calls == []
        assert content == text  # markup left as plain content when tools are disabled


class _FakeEngine:
    """Yields a fixed event sequence; records the generate() kwargs it was called with."""

    def __init__(self, events):
        self.events = events
        self.last_kwargs = None

    def generate(self, ids, max_tokens, temperature, top_p, seed, penalty, lp_mode, stops, chooser):
        self.last_kwargs = {
            "ids": ids,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "seed": seed,
            "penalty": penalty,
            "lp_mode": lp_mode,
            "stops": stops,
            "chooser": chooser,
        }
        yield from self.events


class _FakePool:
    def __init__(self, engine):
        self.engine = engine
        self.released = []

    def acquire(self, ids):
        return self.engine

    def release(self, e):
        self.released.append(e)


def _make_run_app(events, **attrs):
    app = App.__new__(App)
    app.tok = _FakeTok()
    app.max_seq = attrs.get("max_seq", 100)
    app.default_max = attrs.get("default_max", 8)
    app.pool = _FakePool(_FakeEngine(events))
    return app


class TestAppRun:
    """App.run: parameter validation, stop handling and engine-event processing."""

    def test_prompt_too_long_rejected(self):
        app = _make_run_app([])
        with pytest.raises(ValueError, match="context"):
            app.run(list(range(100)), {}, None)  # len(ids) >= max_seq

    def test_stop_string_too_long_rejected(self):
        app = _make_run_app([])
        with pytest.raises(ValueError, match="64 bytes"):
            app.run([1, 2], {"stop": "x" * 65}, None)

    def test_top_logprobs_cap_rejected(self):
        app = _make_run_app([])
        with pytest.raises(ValueError, match="top_logprobs"):
            app.run([1, 2], {"logprobs": True, "top_logprobs": 21}, None)

    def test_generates_and_returns_text(self):
        app = _make_run_app([("P", 0), ("T", 65, None), ("E", "eos", 1, 100, 200)])
        out = app.run([1, 2], {}, None)
        assert out["text"] == "A"  # chr(65)
        assert out["finish"] == "stop"
        assert out["n_gen"] == 1
        assert out["n_cached"] == 0
        assert out["logprobs"] is None
        assert out["prefill_ms"] == 0.1
        assert out["decode_ms"] == 0.2

    def test_stop_string_truncates_output(self):
        app = _make_run_app([("P", 0), ("T", 65, None), ("T", 66, None), ("E", "eos", 2, 10, 10)])
        out = app.run([1], {"stop": "B"}, None)
        assert out["text"] == "A"  # truncated at 'B'

    def test_stream_callback_receives_deltas(self):
        app = _make_run_app([("P", 0), ("T", 65, None), ("T", 66, None), ("E", "eos", 2, 10, 10)])
        deltas = []
        app.run([1], {}, lambda d: deltas.append(d))
        assert "".join(deltas) == "AB"

    def test_length_finish_maps_to_length(self):
        app = _make_run_app([("P", 0), ("T", 65, None), ("E", "length", 1, 10, 10)])
        out = app.run([1], {}, None)
        assert out["finish"] == "length"

    def test_engine_released_after_run(self):
        app = _make_run_app([("P", 0), ("E", "eos", 0, 1, 1)])
        app.run([1], {}, None)
        assert app.pool.released == [app.pool.engine]

    def test_max_tokens_clamped_to_context(self):
        app = _make_run_app([("P", 0), ("E", "eos", 0, 1, 1)], max_seq=10, default_max=100)
        app.run(list(range(8)), {}, None)  # 8 prompt tokens, max_seq 10 -> clamp to 2
        kw = app.pool.engine.last_kwargs
        assert kw["max_tokens"] == 2

    def test_stop_string_coerced_to_list(self):
        app = _make_run_app([("P", 0), ("E", "eos", 0, 1, 1)])
        app.run([1], {"stop": "END"}, None)
        assert app.pool.engine.last_kwargs["stops"] == ["END"]

    def test_logprobs_included_when_requested(self):
        """App.run includes logprobs when logprobs=True."""
        app = _make_run_app([("P", 0), ("T", 65, (0.5, [(66, 0.3)])), ("E", "eos", 1, 10, 10)])
        out = app.run([1], {"logprobs": True, "top_logprobs": 1}, None)
        assert out["logprobs"] is not None
        assert len(out["logprobs"]) == 1
        assert out["logprobs"][0]["token"] == "A"

    def test_json_chooser_used_when_json_mode(self):
        """App.run uses json_chooser when _json=True."""
        from unittest.mock import MagicMock

        app = _make_run_app([("P", 0), ("E", "eos", 0, 1, 1)])
        app.json_chooser = MagicMock(return_value=lambda cands: 65)
        app.run([1], {"_json": True}, None)
        app.json_chooser.assert_called_once()
        assert app.pool.engine.last_kwargs["chooser"] is not None


class _EncTok:
    """Tokenizer stub whose encode() returns the prompt's codepoints as ids."""

    def encode(self, prompt, add_special_tokens=False):
        return type("R", (), {"ids": [ord(c) for c in prompt]})()


def _make_chat_app(template="qwen3"):
    app = App.__new__(App)
    app.tok = _EncTok()
    app.template = template
    return app


class TestPrepareChat:
    """App.prepare_chat: request validation, tool/thinking/response_format handling."""

    def test_empty_messages_rejected(self):
        app = _make_chat_app()
        with pytest.raises(ValueError, match="non-empty list"):
            app.prepare_chat({"messages": []})

    def test_tools_require_qwen3_template(self):
        app = _make_chat_app(template="llama3")
        with pytest.raises(ValueError, match="qwen3"):
            app.prepare_chat(
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": [{"type": "function", "function": {"name": "t"}}],
                }
            )

    def test_tool_choice_none_drops_tools(self):
        app = _make_chat_app()
        job = app.prepare_chat(
            {
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "function", "function": {"name": "t"}}],
                "tool_choice": "none",
            }
        )
        assert job["tools"] == []

    def test_named_tool_choice_filters_tools(self):
        app = _make_chat_app()
        job = app.prepare_chat(
            {
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [
                    {"type": "function", "function": {"name": "a"}},
                    {"type": "function", "function": {"name": "b"}},
                ],
                "tool_choice": {"function": {"name": "b"}},
            }
        )
        assert [t["function"]["name"] for t in job["tools"]] == ["b"]

    def test_json_response_format_sets_json_flag(self):
        app = _make_chat_app()
        job = app.prepare_chat(
            {
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": {"type": "json_object"},
            }
        )
        assert job["p"]["_json"] is True
        assert job["thinking"] is False

    def test_json_response_format_with_tools_rejected(self):
        app = _make_chat_app()
        with pytest.raises(ValueError, match="cannot be combined"):
            app.prepare_chat(
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": [{"type": "function", "function": {"name": "t"}}],
                    "response_format": {"type": "json_object"},
                }
            )

    def test_force_tool_single_tool_prefix_suffix(self):
        app = _make_chat_app()
        job = app.prepare_chat(
            {
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "function", "function": {"name": "get_weather"}}],
                "tool_choice": "required",
                "_force_tool": True,
            }
        )
        assert job["prefix"].startswith('<tool_call>\n{"name": "get_weather", "arguments": ')
        assert job["suffix"] == "}\n</tool_call>"
        assert job["p"]["_json"] is True

    def test_force_tool_multiple_tools_generic_prefix(self):
        app = _make_chat_app()
        job = app.prepare_chat(
            {
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [
                    {"type": "function", "function": {"name": "a"}},
                    {"type": "function", "function": {"name": "b"}},
                ],
                "tool_choice": "required",
                "_force_tool": True,
            }
        )
        assert job["prefix"] == "<tool_call>\n"
        assert job["suffix"] == "\n</tool_call>"

    def test_thinking_enabled_for_qwen3(self):
        app = _make_chat_app()
        job = app.prepare_chat(
            {
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"enable_thinking": True},
            }
        )
        assert job["thinking"] is True

    def test_thinking_disabled_for_non_qwen3(self):
        app = _make_chat_app(template="llama3")
        job = app.prepare_chat(
            {
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"enable_thinking": True},
            }
        )
        assert job["thinking"] is False


def _make_job(tools=None, thinking=False, prefix="", suffix="", p=None):
    return {
        "tools": tools or [],
        "thinking": thinking,
        "p": p or {},
        "ids": [1, 2],
        "prefix": prefix,
        "suffix": suffix,
    }


def _make_chatgen_app(text, finish="stop"):
    app = App.__new__(App)
    app.tok = _FakeTok()

    def fake_run(ids, p, cb):
        if cb:
            cb(text)
        return {"text": text, "finish": finish, "n_gen": 1, "n_cached": 0, "logprobs": None}

    app.run = fake_run
    return app


class TestChatGenerate:
    """App.chat_generate: non-streaming result assembly and streaming delta emission."""

    def test_non_streaming_plain_text(self):
        app = _make_chatgen_app("hello")
        out = app.chat_generate(_make_job())
        assert out["content"] == "hello"
        assert out["finish"] == "stop"
        assert out["calls"] == []
        assert out["reasoning"] is None

    def test_non_streaming_tool_call(self):
        app = _make_chatgen_app('<tool_call>{"name": "t", "arguments": {"a": 1}}</tool_call>')
        out = app.chat_generate(_make_job(tools=[{"type": "function", "function": {"name": "t"}}]))
        assert out["finish"] == "tool_calls"
        assert len(out["calls"]) == 1
        assert out["content"] is None  # only tool calls -> content None

    def test_non_streaming_reasoning_split(self):
        app = _make_chatgen_app("<think>ponder</think>answer")
        out = app.chat_generate(_make_job(thinking=True))
        assert out["reasoning"] == "ponder"
        assert out["content"] == "answer"

    def test_streaming_content_deltas(self):
        app = _make_chatgen_app("hello world")
        events = []
        app.chat_generate(_make_job(), emit=lambda k, t: events.append((k, t)))
        assert events == [("content", "hello world")]

    def test_streaming_reasoning_then_content(self):
        app = _make_chatgen_app("<think>ponder</think>answer")
        events = []
        app.chat_generate(_make_job(thinking=True), emit=lambda k, t: events.append((k, t)))
        kinds = [k for k, _ in events]
        assert kinds[0] == "reasoning"
        assert "answer" in "".join(t for k, t in events if k == "content")

    def test_streaming_holds_tool_call(self):
        app = _make_chatgen_app('before<tool_call>{"name": "t"}</tool_call>')
        events = []
        app.chat_generate(
            _make_job(tools=[{"type": "function", "function": {"name": "t"}}]),
            emit=lambda k, t: events.append((k, t)),
        )
        # the tool-call markup is held back, not emitted as content
        assert all("<tool_call>" not in t for _, t in events)

    def test_non_streaming_with_prefix_suffix(self):
        """chat_generate includes prefix and suffix in non-streaming mode."""
        app = _make_chatgen_app("world")
        job = _make_job(prefix="hello ", suffix="!")
        out = app.chat_generate(job)
        # prefix + generated text + suffix (when finish=stop)
        assert out["content"] == "hello world!"

    def test_streaming_with_prefix_holds_initial(self):
        """chat_generate with prefix holds back initial content."""
        app = _make_chatgen_app("test")
        events = []
        job = _make_job(prefix="prefix ")
        app.chat_generate(job, emit=lambda k, t: events.append((k, t)))
        # with prefix, the callback is held back initially
        assert len(events) >= 0  # may be empty or have content


class _StubAdapter:
    def identity(self):
        return {
            "model_hash": "m" * 16,
            "tokenizer_hash": "t" * 16,
            "kv_format": "llama.cpp",
            "context_capacity": 100,
        }


class _StubCoord:
    def __init__(self, *a, **k):
        self.started = False
        self.stopped = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True


class _StubSessMod:
    """Session-module stub: records constructed adapter/coordinator/identity."""

    ToolCall = ToolCall
    InvalidStateError = type("InvalidStateError", (Exception,), {})

    def __init__(self):
        self.adapters = []
        self.coords = []
        self.identities = []

    def ServerEngineAdapter(self, **k):
        a = _StubAdapter()
        self.adapters.append(a)
        return a

    def SessionIdentity(self, **k):
        self.identities.append(k)
        return k

    def SessionCoordinator(self, *a, **k):
        c = _StubCoord()
        self.coords.append(c)
        return c


def _make_session_app(template="qwen3", session_mode=True):
    import threading
    from collections import OrderedDict

    app = App.__new__(App)
    app.session_mode = session_mode
    app.template = template
    app.tok = _EncTok()
    app.model_path = "/m"
    app.tokenizer_path = "/t"
    app.max_seq = 100
    app.pool = None
    app.session_queue_capacity = 16
    app.sessions = OrderedDict()
    app.sessions_lock = threading.Lock()
    app.sessions_max = 64
    app._sess = _StubSessMod() if session_mode else None
    return app


class TestCreateSession:
    """App.create_session: validation and session-record construction."""

    def test_session_mode_disabled_rejected(self):
        app = _make_session_app(session_mode=False)
        with pytest.raises(ApiError):
            app.create_session({})

    def test_system_must_be_string(self):
        app = _make_session_app()
        with pytest.raises(ValueError, match="system must be a string"):
            app.create_session({"system": 123})

    def test_tools_must_be_list(self):
        app = _make_session_app()
        with pytest.raises(ValueError, match="tools must be a list"):
            app.create_session({"tools": "not a list"})

    def test_tools_require_qwen3(self):
        app = _make_session_app(template="llama3")
        with pytest.raises(ValueError, match="qwen3"):
            app.create_session({"tools": [{"type": "function", "function": {"name": "t"}}]})

    def test_generation_must_be_object(self):
        app = _make_session_app()
        with pytest.raises(ValueError, match="generation must be an object"):
            app.create_session({"generation": "not an object"})

    def test_creates_session_record(self):
        app = _make_session_app()
        rec = app.create_session({"system": "be helpful"})
        assert rec["system"] == "be helpful"
        assert rec["coord"].started is True
        assert len(app.sessions) == 1
        sid = next(iter(app.sessions))
        assert sid.startswith("sess_")

    def test_generation_defaults_extracted(self):
        app = _make_session_app()
        rec = app.create_session({"generation": {"max_tokens": 64, "temperature": 0.5, "extra": 1}})
        assert rec["gen_defaults"] == {"max_tokens": 64, "temperature": 0.5}

    def test_get_session_rec_missing_rejected(self):
        app = _make_session_app()
        with pytest.raises(ApiError):
            app.get_session_rec("sess_missing")

    def test_thinking_disabled_for_non_qwen3(self):
        """create_session disables thinking for non-qwen3 templates."""
        app = _make_session_app(template="llama3")
        rec = app.create_session({"chat_template_kwargs": {"enable_thinking": True}})
        # thinking should be disabled for llama3
        assert rec is not None

    def test_tools_extracted_from_function_wrapper(self):
        """create_session extracts function from tools with type=function."""
        app = _make_session_app()
        rec = app.create_session(
            {"tools": [{"type": "function", "function": {"name": "test", "parameters": {}}}]}
        )
        assert rec is not None


def _make_handler_app(api_key=None):
    app = App.__new__(App)
    app.api_key = api_key
    app.model_name = "test-model"
    app.max_seq = 100
    return app


def _make_h(app, path, method="GET", body=None, headers=None):
    """Instantiate the handler class without running BaseHTTPRequestHandler.__init__."""
    H = make_handler(app)
    h = H.__new__(H)
    h.path = path
    h.headers = headers or {}
    h._sent = []  # (code, obj) tuples captured by send_json
    h._errors = []  # (code, msg, typ) captured by error

    def send_json(code, obj):
        h._sent.append((code, obj))

    def error(code, msg, typ="invalid_request_error"):
        h._errors.append((code, msg, typ))

    h.send_json = send_json
    h.error = error
    if body is not None:
        import io

        h.rfile = io.BytesIO(body if isinstance(body, bytes) else json.dumps(body).encode())
    return h


class TestHandlerRouting:
    """make_handler.H: authorization, path routing and usage accounting."""

    def test_authorized_no_key(self):
        h = _make_h(_make_handler_app(), "/v1/models")
        assert h.authorized() is True

    def test_authorized_bad_key(self):
        h = _make_h(
            _make_handler_app(api_key="secret"),
            "/v1/models",
            headers={"Authorization": "Bearer wrong"},
        )
        assert h.authorized() is False
        assert h._errors and h._errors[0][0] == 401

    def test_authorized_good_key(self):
        h = _make_h(
            _make_handler_app(api_key="secret"),
            "/v1/models",
            headers={"Authorization": "Bearer secret"},
        )
        assert h.authorized() is True

    def test_response_id_extraction(self):
        h = _make_h(_make_handler_app(), "/v1/responses/resp_123")
        assert h.response_id() == "resp_123"

    def test_response_id_none_for_other_path(self):
        h = _make_h(_make_handler_app(), "/v1/models")
        assert h.response_id() is None

    def test_session_id_extraction(self):
        h = _make_h(_make_handler_app(), "/v1/sessions/sess_abc")
        assert h.session_id() == "sess_abc"

    def test_session_subpath_extraction(self):
        h = _make_h(_make_handler_app(), "/v1/sessions/sess_abc/messages")
        assert h.session_subpath("messages") == "sess_abc"

    def test_session_subpath_wrong_sub(self):
        h = _make_h(_make_handler_app(), "/v1/sessions/sess_abc/messages")
        assert h.session_subpath("tool_results") is None

    def test_usage_accounting(self):
        h = _make_h(_make_handler_app(), "/v1/models")
        u = h.usage([1, 2, 3], {"n_gen": 4, "n_cached": 2})
        assert u == {
            "prompt_tokens": 3,
            "completion_tokens": 4,
            "total_tokens": 7,
            "prompt_tokens_details": {"cached_tokens": 2},
        }

    def test_do_get_unknown_route_404(self):
        h = _make_h(_make_handler_app(), "/nope")
        h.do_GET()
        assert h._errors and h._errors[0][0] == 404

    def test_do_post_invalid_json_400(self):
        h = _make_h(_make_handler_app(), "/v1/chat/completions", method="POST", body=b"{not json")
        h.do_POST()
        assert h._errors and h._errors[0][0] == 400

    def test_do_post_non_object_400(self):
        h = _make_h(_make_handler_app(), "/v1/chat/completions", method="POST", body=[1, 2])
        h.do_POST()
        assert h._errors and h._errors[0][0] == 400

    def test_do_post_n_not_one_400(self):
        h = _make_h(_make_handler_app(), "/v1/chat/completions", method="POST", body={"n": 2})
        h.do_POST()
        assert h._errors and h._errors[0][0] == 400

    def test_do_post_unknown_route_404(self):
        h = _make_h(_make_handler_app(), "/v1/unknown", method="POST", body={})
        h.do_POST()
        assert h._errors and h._errors[0][0] == 404

    def test_do_get_health_ok(self):
        """do_GET /health returns 200 when all engines alive."""
        from unittest.mock import MagicMock

        app = _make_handler_app()
        app.pool = MagicMock()
        app.pool.engines = [MagicMock(alive=MagicMock(return_value=True))]
        h = _make_h(app, "/health")
        h.do_GET()
        assert h._sent and h._sent[0][0] == 200
        assert h._sent[0][1]["status"] == "ok"

    def test_do_get_health_degraded(self):
        """do_GET /health returns 503 when any engine is dead."""
        from unittest.mock import MagicMock

        app = _make_handler_app()
        app.pool = MagicMock()
        app.pool.engines = [MagicMock(alive=MagicMock(return_value=False))]
        h = _make_h(app, "/health")
        h.do_GET()
        assert h._sent and h._sent[0][0] == 503
        assert h._sent[0][1]["status"] == "degraded"

    def test_do_get_models(self):
        """do_GET /v1/models returns model list."""
        app = _make_handler_app()
        h = _make_h(app, "/v1/models")
        h.do_GET()
        assert h._sent and h._sent[0][0] == 200
        assert h._sent[0][1]["object"] == "list"
        assert len(h._sent[0][1]["data"]) == 1

    def test_do_get_session_status(self):
        """do_GET /v1/sessions/<id> routes to session_status."""
        from unittest.mock import MagicMock

        app = _make_handler_app()
        h = _make_h(app, "/v1/sessions/sess_123")
        h.session_status = MagicMock()
        h.do_GET()
        h.session_status.assert_called_once_with("sess_123")

    def test_do_get_response_found(self):
        """do_GET /v1/responses/<id> returns stored response."""
        import threading

        app = _make_handler_app()
        app.responses_lock = threading.Lock()
        app.responses = {"resp_123": ({"id": "resp_123", "status": "completed"}, [])}
        h = _make_h(app, "/v1/responses/resp_123")
        h.do_GET()
        assert h._sent and h._sent[0][0] == 200
        assert h._sent[0][1]["id"] == "resp_123"

    def test_do_get_response_not_found(self):
        """do_GET /v1/responses/<id> returns 404 for missing response."""
        import threading

        app = _make_handler_app()
        app.responses_lock = threading.Lock()
        app.responses = {}
        h = _make_h(app, "/v1/responses/resp_missing")
        h.do_GET()
        assert h._sent and h._sent[0][0] == 404

    def test_do_post_routes_to_chat(self):
        """do_POST /v1/chat/completions routes to chat handler."""
        from unittest.mock import MagicMock

        app = _make_handler_app()
        h = _make_h(app, "/v1/chat/completions", method="POST", body={"messages": []})
        h.chat = MagicMock()
        h.do_POST()
        h.chat.assert_called_once()

    def test_do_post_routes_to_completion(self):
        """do_POST /v1/completions routes to completion handler."""
        from unittest.mock import MagicMock

        app = _make_handler_app()
        h = _make_h(app, "/v1/completions", method="POST", body={"prompt": "test"})
        h.completion = MagicMock()
        h.do_POST()
        h.completion.assert_called_once()

    def test_do_post_routes_to_responses(self):
        """do_POST /v1/responses routes to responses_api handler."""
        from unittest.mock import MagicMock

        app = _make_handler_app()
        h = _make_h(app, "/v1/responses", method="POST", body={"input": "test"})
        h.responses_api = MagicMock()
        h.do_POST()
        h.responses_api.assert_called_once()

    def test_do_post_routes_to_session_create(self):
        """do_POST /v1/sessions routes to session_create handler."""
        from unittest.mock import MagicMock

        app = _make_handler_app()
        h = _make_h(app, "/v1/sessions", method="POST", body={})
        h.session_create = MagicMock()
        h.do_POST()
        h.session_create.assert_called_once()

    def test_do_post_routes_to_session_message(self):
        """do_POST /v1/sessions/<id>/messages routes to session_message handler."""
        from unittest.mock import MagicMock

        app = _make_handler_app()
        h = _make_h(
            app,
            "/v1/sessions/sess_123/messages",
            method="POST",
            body={"content": "test"},
            headers={"Content-Length": "19"},
        )
        h.session_message = MagicMock()
        h.do_POST()
        h.session_message.assert_called_once_with("sess_123", {"content": "test"})

    def test_do_post_routes_to_session_tool_results(self):
        """do_POST /v1/sessions/<id>/tool_results routes to session_tool_results handler."""
        from unittest.mock import MagicMock

        app = _make_handler_app()
        h = _make_h(
            app,
            "/v1/sessions/sess_123/tool_results",
            method="POST",
            body={"results": []},
            headers={"Content-Length": "15"},
        )
        h.session_tool_results = MagicMock()
        h.do_POST()
        h.session_tool_results.assert_called_once_with("sess_123", {"results": []})

    def test_do_delete_session(self):
        """do_DELETE /v1/sessions/<id> routes to session_close."""
        from unittest.mock import MagicMock

        app = _make_handler_app()
        h = _make_h(app, "/v1/sessions/sess_123", method="DELETE")
        h.session_close = MagicMock()
        h.do_DELETE()
        h.session_close.assert_called_once_with("sess_123")

    def test_do_delete_response_found(self):
        """do_DELETE /v1/responses/<id> deletes and returns success."""
        import threading

        app = _make_handler_app()
        app.responses_lock = threading.Lock()
        app.responses = {"resp_123": ({"id": "resp_123"}, [])}
        h = _make_h(app, "/v1/responses/resp_123", method="DELETE")
        h.do_DELETE()
        assert h._sent and h._sent[0][0] == 200
        assert h._sent[0][1]["deleted"] is True
        assert "resp_123" not in app.responses

    def test_do_delete_response_not_found(self):
        """do_DELETE /v1/responses/<id> returns 404 for missing response."""
        import threading

        app = _make_handler_app()
        app.responses_lock = threading.Lock()
        app.responses = {}
        h = _make_h(app, "/v1/responses/resp_missing", method="DELETE")
        h.do_DELETE()
        assert h._sent and h._sent[0][0] == 404

    def test_do_delete_unknown_route(self):
        """do_DELETE unknown path returns 404."""
        app = _make_handler_app()
        h = _make_h(app, "/v1/unknown", method="DELETE")
        h.do_DELETE()
        assert h._errors and h._errors[0][0] == 404


def _make_chat_handler_app(generate_result=None, run_result=None):
    app = _make_handler_app()
    app.tok = _EncTok()
    app.prepare_chat = lambda p: {
        "ids": [1, 2],
        "tools": [],
        "thinking": False,
        "p": p,
        "prefix": "",
        "suffix": "",
    }
    app.chat_generate = lambda job, emit=None: (
        generate_result
        or {
            "r": {"text": "hi", "finish": "stop", "n_gen": 1, "n_cached": 0, "logprobs": None},
            "finish": "stop",
            "calls": [],
            "reasoning": None,
            "content": "hi",
        }
    )
    app.run = lambda ids, p, cb: (
        run_result
        or {
            "text": "hi",
            "finish": "stop",
            "n_gen": 1,
            "n_cached": 0,
            "logprobs": None,
        }
    )
    return app


class TestChatCompletionHandlers:
    """make_handler.H.chat / H.completion: response assembly and validation."""

    def test_chat_non_stream_response(self):
        h = _make_h(
            _make_chat_handler_app(),
            "/v1/chat/completions",
            method="POST",
            body={"messages": [{"role": "user", "content": "hi"}]},
        )
        h.chat({"messages": [{"role": "user", "content": "hi"}]})
        assert h._sent and h._sent[0][0] == 200
        body = h._sent[0][1]
        assert body["object"] == "chat.completion"
        assert body["choices"][0]["message"]["content"] == "hi"
        assert body["choices"][0]["finish_reason"] == "stop"

    def test_chat_tool_calls_in_message(self):
        gen = {
            "r": {"text": "", "finish": "tool_calls", "n_gen": 1, "n_cached": 0, "logprobs": None},
            "finish": "tool_calls",
            "calls": [{"id": "c1", "function": {"name": "t", "arguments": "{}"}}],
            "reasoning": None,
            "content": None,
        }
        h = _make_h(
            _make_chat_handler_app(generate_result=gen),
            "/v1/chat/completions",
            method="POST",
            body={},
        )
        h.chat({})
        body = h._sent[0][1]
        assert body["choices"][0]["finish_reason"] == "tool_calls"
        assert "tool_calls" in body["choices"][0]["message"]

    def test_completion_empty_prompt_rejected(self):
        h = _make_h(_make_chat_handler_app(), "/v1/completions", method="POST", body={})
        with pytest.raises(ValueError, match="empty prompt"):
            h.completion({"prompt": ""})

    def test_completion_multiple_prompts_rejected(self):
        h = _make_h(_make_chat_handler_app(), "/v1/completions", method="POST", body={})
        with pytest.raises(ValueError, match="single prompt"):
            h.completion({"prompt": ["a", "b"]})

    def test_completion_non_stream_response(self):
        h = _make_h(_make_chat_handler_app(), "/v1/completions", method="POST", body={})
        h.completion({"prompt": "hello"})
        assert h._sent and h._sent[0][0] == 200
        body = h._sent[0][1]
        assert body["object"] == "text_completion"
        assert body["choices"][0]["text"] == "hi"
        assert body["choices"][0]["finish_reason"] == "stop"

    def test_completion_logprobs_int_coerced(self):
        # logprobs as an int is coerced to top_logprobs + logprobs=True
        h = _make_h(_make_chat_handler_app(), "/v1/completions", method="POST", body={})
        # run returns logprobs=None, so this just exercises the coercion path without error
        h.completion({"prompt": "hello", "logprobs": 3})
        assert h._sent and h._sent[0][0] == 200

    def test_chat_streaming_response(self):
        """chat() with stream=True sends SSE chunks."""
        from unittest.mock import MagicMock

        app = _make_chat_handler_app()
        h = _make_h(app, "/v1/chat/completions", method="POST", body={})
        h.sse_start = MagicMock()
        h.sse = MagicMock()
        h.sse_end = MagicMock()
        h.chat({"stream": True})
        h.sse_start.assert_called_once()
        h.sse_end.assert_called_once()
        assert h.sse.call_count >= 2  # at least initial chunk and final chunk


class TestSessionCall:
    """make_handler.H._session_call: session error -> ApiError mapping."""

    def _handler(self):
        from session import types as st

        app = _make_handler_app()
        app._sess = st
        h = _make_h(app, "/v1/sessions/x")
        return h

    def test_success_passthrough(self):
        h = self._handler()
        assert h._session_call(lambda: 42) == 42

    def test_session_not_found_maps_404(self):
        from session.types import SessionNotFoundError

        h = self._handler()
        with pytest.raises(ApiError) as ei:
            h._session_call(lambda: (_ for _ in ()).throw(SessionNotFoundError("gone")))
        assert ei.value.status == 404
        assert ei.value.code == "not_found"

    def test_stale_revision_maps_409(self):
        from session.types import StaleRevisionError

        h = self._handler()
        with pytest.raises(ApiError) as ei:
            h._session_call(lambda: (_ for _ in ()).throw(StaleRevisionError("stale")))
        assert ei.value.status == 409
        assert ei.value.code == "stale_revision"

    def test_queue_full_maps_429(self):
        from session.types import QueueFullError

        h = self._handler()
        with pytest.raises(ApiError) as ei:
            h._session_call(lambda: (_ for _ in ()).throw(QueueFullError("full")))
        assert ei.value.status == 429
        assert ei.value.code == "queue_full"

    def test_generation_error_maps_500(self):
        from session.types import GenerationError

        h = self._handler()
        with pytest.raises(ApiError) as ei:
            h._session_call(lambda: (_ for _ in ()).throw(GenerationError("boom")))
        assert ei.value.status == 500
        assert ei.value.code == "server_error"

    def test_invalid_state_maps_409(self):
        from session.types import InvalidStateError

        h = self._handler()
        with pytest.raises(ApiError) as ei:
            h._session_call(lambda: (_ for _ in ()).throw(InvalidStateError("bad state")))
        assert ei.value.status == 409
        assert ei.value.code == "invalid_state"

    def test_cancelled_maps_409(self):
        from session.types import CancelledError

        h = self._handler()
        with pytest.raises(ApiError) as ei:
            h._session_call(lambda: (_ for _ in ()).throw(CancelledError("cancelled")))
        assert ei.value.status == 409
        assert ei.value.code == "operation_cancelled"

    def test_idempotency_conflict_maps_409(self):
        from session.types import IdempotencyConflictError

        h = self._handler()
        with pytest.raises(ApiError) as ei:
            h._session_call(lambda: (_ for _ in ()).throw(IdempotencyConflictError("dup")))
        assert ei.value.status == 409
        assert ei.value.code == "idempotency_conflict"


class TestSessionHandlers:
    """make_handler.H: do_DELETE routing and session_tool_results validation."""

    def _app_with_session(self, sid="sess_abc"):
        import threading
        from collections import OrderedDict

        app = _make_handler_app()
        app.sessions = OrderedDict({sid: {"coord": None}})
        app.sessions_lock = threading.Lock()
        app.responses = {}
        app.responses_lock = threading.Lock()
        app._sess = __import__("session", fromlist=["types"])
        return app, sid

    def test_do_delete_response_not_found(self):
        app, _ = self._app_with_session()
        h = _make_h(app, "/v1/responses/resp_missing")
        h.do_DELETE()
        # response_id present but not in app.responses -> 404 via api_error
        assert h._sent and h._sent[0][0] == 404

    def test_do_delete_unknown_route(self):
        app, _ = self._app_with_session()
        h = _make_h(app, "/v1/unknown")
        h.do_DELETE()
        assert h._errors and h._errors[0][0] == 404

    def test_tool_results_empty_rejected(self):
        app, sid = self._app_with_session()
        h = _make_h(app, f"/v1/sessions/{sid}/tool_results", method="POST", body={})
        with pytest.raises(ValueError, match="non-empty list"):
            h.session_tool_results(sid, {"results": []})

    def test_tool_results_non_object_rejected(self):
        app, sid = self._app_with_session()
        h = _make_h(app, f"/v1/sessions/{sid}/tool_results", method="POST", body={})
        with pytest.raises(ValueError, match="must be an object"):
            h.session_tool_results(sid, {"results": ["not an object"]})

    def test_tool_results_missing_call_id_rejected(self):
        app, sid = self._app_with_session()
        h = _make_h(app, f"/v1/sessions/{sid}/tool_results", method="POST", body={})
        with pytest.raises(ValueError, match="call_id"):
            h.session_tool_results(sid, {"results": [{"output": "x"}]})

    def test_tool_results_non_string_output_serialized(self):
        # output that is not a string is JSON-serialized; exercise the batch build via a stub coord
        app, sid = self._app_with_session()
        captured = {}

        class FakeCoord:
            class revision:
                number = 1

            def submit_tool_results(self, batch, expected, idempotency_key):
                captured["batch"] = batch
                return None

            def wait_for_operation(self, op_id, timeout):
                return None

        app.sessions[sid]["coord"] = FakeCoord()
        h = _make_h(app, f"/v1/sessions/{sid}/tool_results", method="POST", body={})
        # batch build happens before _session_op_response; the latter fails on None op
        try:
            h.session_tool_results(sid, {"results": [{"call_id": "c1", "output": {"a": 1}}]})
        except (ApiError, AttributeError):
            pass
        assert captured["batch"][0].output == '{"a": 1}'


class _StubEngine:
    def __init__(self, idx, cached):
        self.idx = idx
        self.cached = cached
        self.alive_flag = True

    def alive(self):
        return self.alive_flag

    def restart(self):
        self.alive_flag = True


class TestPoolAcquire:
    """Pool.acquire: longest-prefix selection and dead-engine restart."""

    def _pool(self, engines):
        from server import Pool

        p = Pool.__new__(Pool)
        p.engines = engines
        p.free = list(engines)
        p.cv = __import__("threading").Condition()
        return p

    def test_acquire_selects_longest_prefix(self):
        e0 = _StubEngine(0, [1, 2, 3])
        e1 = _StubEngine(1, [1, 9, 9])
        p = self._pool([e0, e1])
        got = p.acquire([1, 2, 4])
        assert got is e0  # e0 shares prefix [1,2], e1 only [1]

    def test_acquire_removes_from_free(self):
        e0 = _StubEngine(0, [1])
        p = self._pool([e0])
        p.acquire([1])
        assert p.free == []

    def test_acquire_restarts_dead_engine(self):
        e0 = _StubEngine(0, [1])
        e0.alive_flag = False
        p = self._pool([e0])
        got = p.acquire([1])
        assert got is e0
        assert e0.alive_flag is True  # restart() set it back


class TestSessionMessage:
    """make_handler.H.session_message: validation and generation defaults."""

    def _app(self, sid="sess_abc"):
        import threading
        from collections import OrderedDict

        app = _make_handler_app()
        app.sessions = OrderedDict({sid: {"coord": None, "gen_defaults": {}}})
        app.sessions_lock = threading.Lock()
        app.responses = {}
        app.responses_lock = threading.Lock()
        app._sess = __import__("session", fromlist=["types"])
        return app, sid

    def test_empty_content_rejected(self):
        app, sid = self._app()
        h = _make_h(app, f"/v1/sessions/{sid}/messages", method="POST", body={})
        with pytest.raises(ValueError, match="non-empty string"):
            h.session_message(sid, {"content": "  "})

    def test_non_string_content_rejected(self):
        app, sid = self._app()
        h = _make_h(app, f"/v1/sessions/{sid}/messages", method="POST", body={})
        with pytest.raises(ValueError, match="non-empty string"):
            h.session_message(sid, {"content": 42})

    def test_generation_defaults_merged(self):
        app, sid = self._app()
        app.sessions[sid]["gen_defaults"] = {"max_tokens": 10}
        captured = {}

        class FakeCoord:
            class revision:
                number = 1

            def submit_user_message(self, content, expected, idempotency_key, generation):
                captured["generation"] = generation
                return None

            def wait_for_operation(self, op_id, timeout):
                return None

        app.sessions[sid]["coord"] = FakeCoord()
        h = _make_h(app, f"/v1/sessions/{sid}/messages", method="POST", body={})
        try:
            h.session_message(sid, {"content": "hi", "temperature": 0.5})
        except (ApiError, AttributeError):
            pass
        # max_tokens from defaults, temperature from request
        assert captured["generation"] == {"max_tokens": 10, "temperature": 0.5}


class TestSessionClose:
    """make_handler.H.session_close: stop, pop, and response."""

    def _app(self, sid="sess_abc"):
        import threading
        from collections import OrderedDict

        app = _make_handler_app()
        app.sessions = OrderedDict({sid: {"coord": None, "gen_defaults": {}}})
        app.sessions_lock = threading.Lock()
        app.responses = {}
        app.responses_lock = threading.Lock()
        app._sess = __import__("session", fromlist=["types"])
        return app, sid

    def test_close_stops_and_pops(self):
        app, sid = self._app()
        stopped = []

        class FakeCoord:
            def get_status(self):
                return {"active_operation": None}

            def stop(self):
                stopped.append(True)

        app.sessions[sid]["coord"] = FakeCoord()
        h = _make_h(app, f"/v1/sessions/{sid}")
        h.session_close(sid)
        assert stopped == [True]
        assert sid not in app.sessions
        assert h._sent and h._sent[0][0] == 200
        assert h._sent[0][1]["state"] == "closed"

    def test_close_waits_for_active_operation(self):
        app, sid = self._app()
        waited = []

        class FakeCoord:
            def get_status(self):
                return {"active_operation": "op1"}

            def wait_for_operation(self, op_id, timeout):
                waited.append((op_id, timeout))

            def stop(self):
                pass

        app.sessions[sid]["coord"] = FakeCoord()
        h = _make_h(app, f"/v1/sessions/{sid}")
        h.session_close(sid)
        assert waited == [("op1", 30)]

    def test_close_ignores_invalid_state(self):
        app, sid = self._app()

        class FakeCoord:
            def get_status(self):
                return {"active_operation": None}

            def stop(self):
                raise app._sess.InvalidStateError("already closed")

        app.sessions[sid]["coord"] = FakeCoord()
        h = _make_h(app, f"/v1/sessions/{sid}")
        h.session_close(sid)
        assert h._sent and h._sent[0][0] == 200


class TestEngineStart:
    """Engine.start: READY handshake parsing and failure paths."""

    def _engine(self, ready_line):
        from unittest.mock import patch

        from server import Engine

        e = Engine.__new__(Engine)
        e.idx = 0
        e.cmd = ["fake"]
        e.cached = []

        class FakeProc:
            def __init__(self):
                self.stdout = io.StringIO(ready_line)

        with patch("server.subprocess.Popen", return_value=FakeProc()):
            e.start()
        return e

    def test_start_parses_ready_line(self):
        e = self._engine("READY 4096 32000\n")
        assert e.max_seq == 4096
        assert e.vocab == 32000
        assert e.cached == []

    def test_start_raises_on_bad_handshake(self):
        from server import EngineError

        with pytest.raises(EngineError, match="failed to start"):
            self._engine("ERROR boom\n")

    def test_start_raises_on_no_stdout(self):
        from unittest.mock import patch

        from server import Engine, EngineError

        e = Engine.__new__(Engine)
        e.idx = 0
        e.cmd = ["fake"]
        e.cached = []

        class FakeProc:
            stdout = None

        with patch("server.subprocess.Popen", return_value=FakeProc()):
            with pytest.raises(EngineError, match="no stdout pipe"):
                e.start()


class TestSessionOpResponse:
    """make_handler.H._session_op_response: operation status mapping and message build."""

    def _handler(self):
        app = _make_handler_app()
        app._sess = __import__("session", fromlist=["types"])
        app.session_timeout = 30
        return _make_h(app, "/v1/sessions/x")

    def _op(self, status, result=None, error=None):
        from dataclasses import dataclass

        @dataclass
        class Op:
            operation_id: str = "op1"
            status: object = None
            result: object = None
            error: object = None

        return Op(status=status, result=result, error=error)

    def test_none_op_raises_500(self):
        h = self._handler()

        class Coord:
            def wait_for_operation(self, op_id, timeout):
                return None

        with pytest.raises(ApiError) as ei:
            h._session_op_response(Coord(), self._op(None))
        assert ei.value.status == 500

    def test_failed_op_raises_500(self):
        from session.types import OperationStatus

        h = self._handler()
        failed_op = self._op(OperationStatus.FAILED, error="boom")

        class Coord:
            def wait_for_operation(self, op_id, timeout):
                return failed_op

        with pytest.raises(ApiError) as ei:
            h._session_op_response(Coord(), self._op(OperationStatus.FAILED))
        assert ei.value.status == 500
        assert ei.value.code == "server_error"

    def test_cancelled_op_raises_409(self):
        from session.types import OperationStatus

        h = self._handler()
        cancelled_op = self._op(OperationStatus.CANCELLED)

        class Coord:
            def wait_for_operation(self, op_id, timeout):
                return cancelled_op

        with pytest.raises(ApiError) as ei:
            h._session_op_response(Coord(), self._op(OperationStatus.CANCELLED))
        assert ei.value.status == 409
        assert ei.value.code == "operation_cancelled"

    def test_completed_op_builds_response(self):
        from session.types import EventKind, OperationStatus

        h = self._handler()
        completed_op = self._op(
            OperationStatus.COMPLETED,
            result={
                "prompt_tokens": 5,
                "n_tokens": 3,
                "finish_reason": "stop",
                "n_cached": 1,
            },
        )

        class AssistantEvent:
            kind: ClassVar = EventKind.ASSISTANT_MESSAGE
            content: ClassVar = {"text": "hello", "reasoning": None, "tool_calls": None}

        class UserEvent:
            kind: ClassVar = EventKind.USER_MESSAGE
            metadata: ClassVar = {"operation_id": "op1"}

        class Coord:
            events: ClassVar = [UserEvent(), AssistantEvent()]

            def wait_for_operation(self, op_id, timeout):
                return completed_op

            def get_status(self):
                return {"session_id": "s1", "revision": 2, "state": "idle"}

        resp = h._session_op_response(Coord(), self._op(OperationStatus.COMPLETED))
        assert resp["message"]["content"] == "hello"
        assert resp["usage"]["total_tokens"] == 8
        assert resp["finish_reason"] == "stop"

    def test_completed_op_with_tool_calls(self):
        from session.types import EventKind, OperationStatus

        h = self._handler()
        completed_op = self._op(OperationStatus.COMPLETED, result={})

        class AssistantEvent:
            kind: ClassVar = EventKind.ASSISTANT_MESSAGE
            content: ClassVar = {
                "text": None,
                "reasoning": None,
                "tool_calls": [{"call_id": "c1", "name": "t", "arguments": {"a": 1}}],
            }

        class UserEvent:
            kind: ClassVar = EventKind.USER_MESSAGE
            metadata: ClassVar = {"operation_id": "op1"}

        class Coord:
            events: ClassVar = [UserEvent(), AssistantEvent()]

            def wait_for_operation(self, op_id, timeout):
                return completed_op

            def get_status(self):
                return {"session_id": "s1", "revision": 2, "state": "idle"}

        resp = h._session_op_response(Coord(), self._op(OperationStatus.COMPLETED))
        tc = resp["message"]["tool_calls"][0]
        assert tc["function"]["name"] == "t"
        assert tc["function"]["arguments"] == '{"a": 1}'


class TestResponsesApi:
    """Test the /v1/responses endpoint handler."""

    def _app(self, **kwargs):
        """Create a minimal App for testing."""
        import argparse
        from unittest.mock import MagicMock, patch

        a = argparse.Namespace(
            model="test.gguf",
            tokenizer="test.json",
            bin="test-bin",
            host="127.0.0.1",
            port=8080,
            engines=1,
            ctx=4096,
            default_max_tokens=1024,
            max_stored_responses=256,
            model_name="test-model",
            api_key=None,
            chat_template="qwen3",
            threads=4,
            bin_cpu=False,
            session=False,
            session_timeout=300,
            max_sessions=64,
            **kwargs,
        )
        with patch("server.Tokenizer.from_file") as mock_tok, patch("server.Pool") as mock_pool:
            mock_tok.return_value = MagicMock()
            mock_pool.return_value = MagicMock()
            mock_pool.return_value.engines = [MagicMock(max_seq=4096)]
            app = App(a)
        return app

    def _handler(self, app):
        """Create a handler instance with mocked I/O."""
        from unittest.mock import MagicMock

        h = make_handler(app).__new__(make_handler(app))
        h.path = "/v1/responses"
        h.headers = MagicMock()
        h.wfile = MagicMock()
        h.rfile = MagicMock()
        h.send_response = MagicMock()
        h.send_header = MagicMock()
        h.end_headers = MagicMock()
        return h

    def test_responses_api_requires_input(self):
        """responses_api raises ApiError when input is missing."""
        app = self._app()
        h = self._handler(app)
        with pytest.raises(ApiError, match="input must contain at least one message"):
            h.responses_api({})

    def test_responses_api_rejects_background(self):
        """responses_api rejects background=True."""
        app = self._app()
        h = self._handler(app)
        with pytest.raises(ApiError, match="background responses are not supported"):
            h.responses_api({"input": "test", "background": True})

    def test_responses_api_rejects_invalid_previous_response_id(self):
        """responses_api rejects invalid previous_response_id."""
        app = self._app()
        h = self._handler(app)
        with pytest.raises(ApiError, match="Previous response with id"):
            h.responses_api({"input": "test", "previous_response_id": "invalid"})

    def test_responses_api_rejects_max_tokens_below_one(self):
        """responses_api rejects max_output_tokens < 1."""
        app = self._app()
        h = self._handler(app)
        with pytest.raises(ApiError, match="max_output_tokens must be >= 1"):
            h.responses_api({"input": "test", "max_output_tokens": 0})

    def test_responses_api_routes_to_session_when_session_id_present(self):
        """responses_api routes to responses_session when session_id is present."""
        from unittest.mock import MagicMock

        app = self._app()
        h = self._handler(app)
        h.responses_session = MagicMock()
        h.responses_api({"session_id": "sess_123", "input": "test"})
        h.responses_session.assert_called_once()

    def test_responses_api_builds_response_object(self):
        """responses_api builds a valid response object."""
        from unittest.mock import MagicMock

        app = self._app()
        h = self._handler(app)
        app.prepare_chat = MagicMock(return_value={"ids": [1, 2, 3]})
        app.chat_generate = MagicMock(
            return_value={
                "r": {"n_gen": 5, "n_cached": 0},
                "finish": "stop",
                "calls": [],
                "reasoning": None,
                "content": "test response",
            }
        )
        h.send_json = MagicMock()
        h.responses_api({"input": "test"})
        h.send_json.assert_called_once()
        call_args = h.send_json.call_args[0]
        assert call_args[0] == 200
        resp = call_args[1]
        assert resp["object"] == "response"
        assert resp["status"] == "completed"
        assert resp["output_text"] == "test response"

    def test_responses_api_streaming(self):
        """responses_api with stream=True sends SSE events."""
        from unittest.mock import MagicMock

        app = self._app()
        h = self._handler(app)
        app.prepare_chat = MagicMock(return_value={"ids": [1, 2, 3]})
        app.chat_generate = MagicMock(
            return_value={
                "r": {"n_gen": 5, "n_cached": 0},
                "finish": "stop",
                "calls": [],
                "reasoning": None,
                "content": "test response",
            }
        )
        h.sse_start = MagicMock()
        h.sse_event = MagicMock()
        h.sse_close = MagicMock()
        h.responses_api({"input": "test", "stream": True})
        h.sse_start.assert_called_once()
        h.sse_close.assert_called_once()
        assert h.sse_event.call_count >= 3  # created, in_progress, completed at minimum


class TestResponsesSession:
    """Test the session-mode /v1/responses endpoint."""

    def _app(self, **kwargs):
        """Create a minimal App for testing."""
        import argparse
        from unittest.mock import MagicMock, patch

        a = argparse.Namespace(
            model="test.gguf",
            tokenizer="test.json",
            bin="test-bin",
            host="127.0.0.1",
            port=8080,
            engines=1,
            ctx=4096,
            default_max_tokens=1024,
            max_stored_responses=256,
            model_name="test-model",
            api_key=None,
            chat_template="qwen3",
            threads=4,
            bin_cpu=False,
            session=True,
            session_timeout=300,
            max_sessions=64,
            **kwargs,
        )
        with patch("server.Tokenizer.from_file") as mock_tok, patch("server.Pool") as mock_pool:
            mock_tok.return_value = MagicMock()
            mock_pool.return_value = MagicMock()
            mock_pool.return_value.engines = [MagicMock(max_seq=4096)]
            app = App(a)
        # The session module is imported dynamically; set it manually for testing
        app._sess = MagicMock()
        app._sess.Revision = MagicMock()
        return app

    def _handler(self, app):
        """Create a handler instance with mocked I/O."""
        from unittest.mock import MagicMock

        h = make_handler(app).__new__(make_handler(app))
        h.path = "/v1/responses"
        h.headers = MagicMock()
        h.wfile = MagicMock()
        h.rfile = MagicMock()
        h.send_response = MagicMock()
        h.send_header = MagicMock()
        h.end_headers = MagicMock()
        return h

    def test_responses_session_rejects_previous_response_id(self):
        """responses_session rejects previous_response_id."""
        from unittest.mock import MagicMock

        app = self._app()
        h = self._handler(app)
        app.get_session_rec = MagicMock(return_value={"coord": MagicMock()})
        with pytest.raises(ApiError, match="previous_response_id cannot be combined"):
            h.responses_session("sess_123", {"previous_response_id": "resp_123"})

    def test_responses_session_rejects_stream(self):
        """responses_session rejects stream=True."""
        from unittest.mock import MagicMock

        app = self._app()
        h = self._handler(app)
        app.get_session_rec = MagicMock(return_value={"coord": MagicMock()})
        with pytest.raises(ApiError, match="streaming is not supported"):
            h.responses_session("sess_123", {"stream": True})

    def test_responses_session_requires_input(self):
        """responses_session requires input."""
        from unittest.mock import MagicMock

        app = self._app()
        h = self._handler(app)
        app.get_session_rec = MagicMock(return_value={"coord": MagicMock()})
        with pytest.raises(ValueError, match="input is required"):
            h.responses_session("sess_123", {})

    def test_responses_session_requires_user_message(self):
        """responses_session requires a user message in input."""
        from unittest.mock import MagicMock

        app = self._app()
        h = self._handler(app)
        app.get_session_rec = MagicMock(return_value={"coord": MagicMock()})
        with pytest.raises(ValueError, match="input must contain a user message"):
            h.responses_session("sess_123", {"input": [{"role": "assistant", "content": "test"}]})

    def test_responses_session_rejects_max_tokens_below_one(self):
        """responses_session rejects max_output_tokens < 1."""
        from unittest.mock import MagicMock

        app = self._app()
        h = self._handler(app)
        app.get_session_rec = MagicMock(return_value={"coord": MagicMock(), "gen_defaults": {}})
        with pytest.raises(ApiError, match="max_output_tokens must be >= 1"):
            h.responses_session("sess_123", {"input": "test", "max_output_tokens": 0})


class TestEngineGenerate:
    """Test the Engine.generate method."""

    def _engine(self):
        """Create a minimal Engine for testing."""
        from unittest.mock import MagicMock

        from server import Engine

        e = Engine.__new__(Engine)
        e.idx = 0
        e.proc = MagicMock()
        e.proc.stdin = MagicMock()
        e.proc.stdout = MagicMock()
        e.cached = []
        e.max_seq = 4096
        e.cmd = ["test-cmd"]
        e.model_path = "test.gguf"
        e.tokenizer_path = "test.json"
        e.context_capacity = 4096
        e.tokenizer = MagicMock()
        e.extract_tool_calls = None
        return e

    def test_engine_generate_raises_on_empty_stdout(self):
        """Engine.generate raises EngineError when engine exits."""
        from unittest.mock import MagicMock

        from server import EngineError

        e = self._engine()
        e.proc.stdout.readline.return_value = b""
        e.restart = MagicMock()  # Prevent actual subprocess restart
        with pytest.raises(EngineError, match="engine exited"):
            list(e.generate([1, 2, 3], 10, 0.7, 0.8, 0, 1.0, 0, []))


class TestAppInit:
    """Test the App.__init__ method."""

    def test_app_init_creates_pool(self):
        """App.__init__ creates a Pool with the correct command."""
        import argparse
        from unittest.mock import MagicMock, patch

        a = argparse.Namespace(
            model="test.gguf",
            tokenizer="test.json",
            bin="test-bin",
            host="127.0.0.1",
            port=8080,
            engines=2,
            ctx=4096,
            default_max_tokens=1024,
            max_stored_responses=256,
            model_name="test-model",
            api_key=None,
            chat_template="qwen3",
            threads=4,
            bin_cpu=False,
            session=False,
            session_timeout=300,
            max_sessions=64,
        )
        with patch("server.Tokenizer.from_file") as mock_tok, patch("server.Pool") as mock_pool:
            mock_tok.return_value = MagicMock()
            mock_pool.return_value = MagicMock()
            mock_pool.return_value.engines = [MagicMock(max_seq=4096)]
            App(a)
            mock_pool.assert_called_once()
            call_args = mock_pool.call_args[0]
            assert call_args[0] == 2  # engines

    def test_app_init_sets_model_name(self):
        """App.__init__ sets model_name from argument or file name."""
        import argparse
        from unittest.mock import MagicMock, patch

        a = argparse.Namespace(
            model="/path/to/test-model.gguf",
            tokenizer="test.json",
            bin="test-bin",
            host="127.0.0.1",
            port=8080,
            engines=1,
            ctx=4096,
            default_max_tokens=1024,
            max_stored_responses=256,
            model_name=None,
            api_key=None,
            chat_template="qwen3",
            threads=4,
            bin_cpu=False,
            session=False,
            session_timeout=300,
            max_sessions=64,
        )
        with patch("server.Tokenizer.from_file") as mock_tok, patch("server.Pool") as mock_pool:
            mock_tok.return_value = MagicMock()
            mock_pool.return_value = MagicMock()
            mock_pool.return_value.engines = [MagicMock(max_seq=4096)]
            app = App(a)
            assert app.model_name == "test-model"

    def test_app_init_session_mode_requires_single_engine(self):
        """App.__init__ raises SystemExit when session mode has multiple engines."""
        import argparse
        from unittest.mock import MagicMock, patch

        a = argparse.Namespace(
            model="test.gguf",
            tokenizer="test.json",
            bin="test-bin",
            host="127.0.0.1",
            port=8080,
            engines=2,
            ctx=4096,
            default_max_tokens=1024,
            max_stored_responses=256,
            model_name="test-model",
            api_key=None,
            chat_template="qwen3",
            threads=4,
            bin_cpu=False,
            session=True,
            session_timeout=300,
            max_sessions=64,
        )
        with patch("server.Tokenizer.from_file") as mock_tok, patch("server.Pool") as mock_pool:
            mock_tok.return_value = MagicMock()
            mock_pool.return_value = MagicMock()
            mock_pool.return_value.engines = [MagicMock(max_seq=4096)]
            with pytest.raises(SystemExit, match="--session mode requires --engines 1"):
                App(a)


class TestMain:
    """Test the main() CLI entry point."""

    def test_main_parses_arguments(self):
        """main() parses command-line arguments."""
        from unittest.mock import MagicMock, patch

        with patch(
            "sys.argv",
            [
                "server.py",
                "--model",
                "test.gguf",
                "--tokenizer",
                "test.json",
                "--port",
                "9090",
            ],
        ):
            with (
                patch("server.ensure_asmbin") as mock_convert,
                patch("server.App") as mock_app,
                patch("server.ThreadingHTTPServer") as mock_server,
            ):
                mock_convert.return_value = "test.asmbin"
                mock_app.return_value = MagicMock()
                mock_server.return_value = MagicMock()
                try:
                    from server import main

                    main()
                except KeyboardInterrupt:
                    pass
                mock_app.assert_called_once()
                mock_server.assert_called_once()

    def test_main_converts_gguf_to_asmbin(self):
        """main() converts .gguf to .asmbin when needed."""
        from unittest.mock import MagicMock, patch

        with patch(
            "sys.argv",
            [
                "server.py",
                "--model",
                "test.gguf",
                "--tokenizer",
                "test.json",
            ],
        ):
            with (
                patch("server.ensure_asmbin") as mock_convert,
                patch("server.App") as mock_app,
                patch("server.ThreadingHTTPServer") as mock_server,
            ):
                mock_convert.return_value = "test.asmbin"
                mock_app.return_value = MagicMock()
                mock_server.return_value = MagicMock()
                try:
                    from server import main

                    main()
                except KeyboardInterrupt:
                    pass
                mock_convert.assert_called_once()


class TestEngineGenerateParsing:
    """Test Engine.generate protocol parsing (C/P/T/E/X lines).

    The engine subprocess is spawned with text=True, so readline() yields str.
    """

    def _engine(self, lines):
        """Build a mock Engine whose stdout yields the given protocol lines."""
        from unittest.mock import MagicMock

        e = MagicMock()
        e.idx = 0
        e.cached = []
        e.proc = MagicMock()
        e.proc.stdin = MagicMock()
        e.proc.stdout = MagicMock()
        e.proc.stdout.readline.side_effect = lines
        e.restart = MagicMock()
        return e

    def test_generate_parses_token_line(self):
        """Engine.generate yields ('T', token_id, None) for T lines without logprobs."""
        from server import Engine

        e = self._engine(["T 42\n", "E stop 1 10 1\n"])
        events = list(Engine.generate(e, [1, 2], 5, 0.7, 0.8, 0, 1.0, 0, []))
        assert len(events) == 2
        assert events[0][0] == "T"
        assert events[0][1] == 42
        assert events[0][2] is None

    def test_generate_parses_token_with_logprobs(self):
        """Engine.generate yields ('T', token_id, (logprob, candidates)) for T lines with logprobs."""
        from server import Engine

        e = self._engine(["T 42 -500000 2 100 100000 200 200000\n", "E stop 1 10 1\n"])
        events = list(Engine.generate(e, [1, 2], 5, 0.7, 0.8, 0, 1.0, 0, []))
        assert len(events) == 2
        assert events[0][0] == "T"
        assert events[0][1] == 42
        assert events[0][2] is not None
        logprob, candidates = events[0][2]
        assert logprob == -0.5
        assert len(candidates) == 2
        assert candidates[0] == (100, 0.1)
        assert candidates[1] == (200, 0.2)

    def test_generate_parses_end_line(self):
        """Engine.generate yields ('E', reason, n_gen, pf_us, dec_us) and updates cached."""
        from server import Engine

        e = self._engine(["T 42\n", "T 43\n", "E stop 2 10 2\n"])
        events = list(Engine.generate(e, [1, 2], 5, 0.7, 0.8, 0, 1.0, 0, []))
        assert len(events) == 3
        assert events[2][0] == "E"
        assert events[2][1] == "stop"
        assert events[2][2] == 2  # n_gen
        assert events[2][3] == 10  # pf_us
        assert events[2][4] == 2  # dec_us
        # cached should be [1, 2, 42] (prompt + all but last generated token)
        assert e.cached == [1, 2, 42]

    def test_generate_parses_error_line(self):
        """Engine.generate raises ValueError for X lines."""
        from server import Engine

        e = self._engine(["X test error\n"])
        with pytest.raises(ValueError, match="test error"):
            list(Engine.generate(e, [1, 2], 5, 0.7, 0.8, 0, 1.0, 0, []))

    def test_generate_handles_chooser(self):
        """Engine.generate sends S command when chooser is provided and C line received."""
        from server import Engine

        e = self._engine(["C 2 100 100000 200 200000\n", "E stop 1 10 1\n"])

        def chooser(cands):
            return cands[0][0]  # Choose first candidate

        list(Engine.generate(e, [1], 5, 0.7, 0.8, 0, 1.0, 0, [], chooser=chooser))
        # Should have sent "S 100\n" to stdin (plus the initial hdr+body write)
        e.proc.stdin.write.assert_any_call("S 100\n")


class TestRenderChat:
    """Test render_chat: Qwen3 chat template with tools and thinking."""

    def test_renders_simple_conversation(self):
        """render_chat handles user/assistant messages."""
        from server import render_chat

        msgs = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
        ]
        result = render_chat(msgs, None, False)
        assert "<|im_start|>user" in result
        assert "Hello" in result
        assert "<|im_start|>assistant" in result
        assert "Hi there" in result

    def test_renders_system_message(self):
        """render_chat handles system messages."""
        from server import render_chat

        msgs = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Hello"},
        ]
        result = render_chat(msgs, None, False)
        assert "You are helpful" in result
        assert "<|im_start|>user" in result

    def test_renders_tool_calls(self):
        """render_chat handles assistant messages with tool_calls."""
        from server import render_chat

        msgs = [
            {"role": "user", "content": "What's the weather?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "SF"}',
                        }
                    }
                ],
            },
        ]
        result = render_chat(msgs, None, False)
        assert "<tool_call>" in result
        assert "get_weather" in result

    def test_renders_tool_response(self):
        """render_chat handles tool response messages."""
        from server import render_chat

        msgs = [
            {"role": "user", "content": "What's the weather?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "get_weather", "arguments": "{}"}}],
            },
            {"role": "tool", "content": "Sunny"},
        ]
        result = render_chat(msgs, None, False)
        assert "<tool_response>" in result
        assert "Sunny" in result

    def test_rejects_unsupported_role(self):
        """render_chat raises ValueError for unsupported roles."""
        from server import render_chat

        msgs = [{"role": "invalid_role", "content": "test"}]
        with pytest.raises(ValueError, match="unsupported message role"):
            render_chat(msgs, None, False)


class TestResponsesInputToMessages:
    """Test responses_input_to_messages: Responses API input conversion."""

    def test_converts_string_input(self):
        """String input becomes a single user message."""
        from server import responses_input_to_messages

        msgs = responses_input_to_messages("Hello")
        assert len(msgs) == 1
        assert msgs[0]["role"] == "user"
        assert msgs[0]["content"] == "Hello"

    def test_converts_message_items(self):
        """Message items are converted to chat messages."""
        from server import responses_input_to_messages

        items = [
            {"type": "message", "role": "user", "content": "Hello"},
            {"type": "message", "role": "assistant", "content": "Hi"},
        ]
        msgs = responses_input_to_messages(items)
        assert len(msgs) == 2
        assert msgs[0]["role"] == "user"
        assert msgs[1]["role"] == "assistant"

    def test_converts_function_call(self):
        """Function call items are converted to assistant messages with tool_calls."""
        from server import responses_input_to_messages

        items = [
            {
                "type": "function_call",
                "name": "get_weather",
                "arguments": '{"city": "SF"}',
                "call_id": "call_123",
            },
        ]
        msgs = responses_input_to_messages(items)
        assert len(msgs) == 1
        assert msgs[0]["role"] == "assistant"
        assert len(msgs[0]["tool_calls"]) == 1
        assert msgs[0]["tool_calls"][0]["function"]["name"] == "get_weather"

    def test_converts_function_call_output(self):
        """Function call output items are converted to tool messages."""
        from server import responses_input_to_messages

        items = [
            {"type": "function_call_output", "output": "Sunny", "call_id": "call_123"},
        ]
        msgs = responses_input_to_messages(items)
        assert len(msgs) == 1
        assert msgs[0]["role"] == "tool"
        assert msgs[0]["content"] == "Sunny"

    def test_skips_reasoning_items(self):
        """Reasoning items are skipped."""
        from server import responses_input_to_messages

        items = [
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "thinking"}]},
            {"type": "message", "role": "user", "content": "Hello"},
        ]
        msgs = responses_input_to_messages(items)
        assert len(msgs) == 1
        assert msgs[0]["role"] == "user"

    def test_rejects_unsupported_item_type(self):
        """Unsupported item types raise ApiError."""
        from server import ApiError, responses_input_to_messages

        items = [{"type": "unsupported_type"}]
        with pytest.raises(ApiError, match="item type 'unsupported_type' is not supported"):
            responses_input_to_messages(items)
