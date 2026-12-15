"""Tests for server.py utilities (JsonPrefix, content_text, parse_tool_calls)."""

import sys
from pathlib import Path
from typing import ClassVar

import pytest

# Add scripts to path
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from server import App, JsonPrefix, content_text, parse_tool_calls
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


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
