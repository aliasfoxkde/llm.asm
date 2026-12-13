"""Tests for server.py utilities (JsonPrefix, content_text, parse_tool_calls)."""

import pytest
from pathlib import Path
import sys

# Add scripts to path
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from server import JsonPrefix, content_text, parse_tool_calls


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
        text = (
            '<tool_call>{"name": "test1"}</tool_call>'
            '<tool_call>{"name": "test2"}</tool_call>'
        )
        calls = parse_tool_calls(text)
        assert [c["function"]["name"] for c in calls] == ["test1", "test2"]

    def test_missing_name_defaults_empty(self):
        calls = parse_tool_calls("<tool_call>{}</tool_call>")
        assert calls[0]["function"]["name"] == ""


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
