"""Tests for scripts/server.py pure functions (no engine/binary dependency).

Covers JsonPrefix (incremental JSON validator), content_text, render_chat,
render_plain, and parse_tool_calls.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from server import JsonPrefix, content_text, parse_tool_calls, render_chat, render_plain


class TestJsonPrefix:
    """Tests for the incremental JSON prefix validator."""

    def test_empty_object(self):
        jp = JsonPrefix()
        assert jp.feed("{")
        assert jp.feed("}")
        assert jp.done

    def test_simple_object(self):
        jp = JsonPrefix()
        for ch in '{"a": 1}':
            assert jp.feed(ch), f"Failed at {ch!r}"
        assert jp.done

    def test_nested_object(self):
        jp = JsonPrefix()
        for ch in '{"a": {"b": 2}}':
            assert jp.feed(ch), f"Failed at {ch!r}"
        assert jp.done

    def test_array(self):
        jp = JsonPrefix(top_object=False)
        for ch in "[1, 2, 3]":
            assert jp.feed(ch), f"Failed at {ch!r}"
        assert jp.done

    def test_string_value(self):
        jp = JsonPrefix()
        for ch in '{"key": "value"}':
            assert jp.feed(ch), f"Failed at {ch!r}"
        assert jp.done

    def test_string_with_escape(self):
        jp = JsonPrefix()
        for ch in '{"key": "val\\\\ue"}':
            assert jp.feed(ch), f"Failed at {ch!r}"
        assert jp.done

    def test_number_integer(self):
        jp = JsonPrefix()
        for ch in '{"n": 42}':
            assert jp.feed(ch), f"Failed at {ch!r}"
        assert jp.done

    def test_number_float(self):
        jp = JsonPrefix()
        for ch in '{"n": 3.14}':
            assert jp.feed(ch), f"Failed at {ch!r}"
        assert jp.done

    def test_number_exponent(self):
        jp = JsonPrefix()
        for ch in '{"n": 1e10}':
            assert jp.feed(ch), f"Failed at {ch!r}"
        assert jp.done

    def test_number_negative(self):
        jp = JsonPrefix()
        for ch in '{"n": -5}':
            assert jp.feed(ch), f"Failed at {ch!r}"
        assert jp.done

    def test_boolean_true(self):
        jp = JsonPrefix()
        for ch in '{"b": true}':
            assert jp.feed(ch), f"Failed at {ch!r}"
        assert jp.done

    def test_boolean_false(self):
        jp = JsonPrefix()
        for ch in '{"b": false}':
            assert jp.feed(ch), f"Failed at {ch!r}"
        assert jp.done

    def test_null(self):
        jp = JsonPrefix()
        for ch in '{"n": null}':
            assert jp.feed(ch), f"Failed at {ch!r}"
        assert jp.done

    def test_invalid_top_level_array(self):
        jp = JsonPrefix(top_object=True)
        assert not jp.feed("[")

    def test_top_object_false_allows_array(self):
        jp = JsonPrefix(top_object=False)
        assert jp.feed("[")
        assert jp.feed("]")
        assert jp.done

    def test_invalid_key(self):
        jp = JsonPrefix()
        jp.feed("{")
        assert not jp.feed("x")  # keys must be strings

    def test_missing_colon(self):
        jp = JsonPrefix()
        jp.feed('{"a"')
        assert not jp.feed("1")  # missing colon

    def test_trailing_comma_object_rejected(self):
        jp = JsonPrefix()
        for ch in '{"a": 1,':
            assert jp.feed(ch), f"Failed at {ch!r}"
        # After comma in obj_next, expects key or }, but } is not valid after comma
        assert not jp.feed("}")

    def test_whitespace_handling(self):
        jp = JsonPrefix()
        for ch in '{  "a"  :  1  }':
            assert jp.feed(ch), f"Failed at {ch!r}"
        assert jp.done

    def test_whitespace_limit(self):
        jp = JsonPrefix()
        jp.feed("{")
        # Feed more than MAX_WS whitespace
        for _ in range(JsonPrefix.MAX_WS + 1):
            if not jp.feed(" "):
                break
        else:
            pytest.fail("Should have rejected excessive whitespace")

    def test_depth_limit(self):
        jp = JsonPrefix()
        # Feed valid nested JSON: {"a":{"a":...}}
        # MAX_DEPTH=64 means 64 levels of nesting are allowed
        depth = 0
        for _ in range(JsonPrefix.MAX_DEPTH):
            assert jp.feed("{"), f"Failed at depth {depth}"
            depth += 1
            for ch in '"a":':
                assert jp.feed(ch), f"Failed at char {ch!r} depth {depth}"
        # One more level should fail
        assert not jp.feed("{")

    def test_copy_independence(self):
        jp = JsonPrefix()
        # Feed to a valid state: {"a":
        for ch in '{"a":':
            jp.feed(ch)
        jp2 = jp.copy()
        # Both should be in the same state after copy
        assert jp2.state == jp.state
        # Complete the JSON in the copy
        for ch in "1}":
            assert jp2.feed(ch)
        assert jp2.done
        # Original should still be in the same state (not done)
        assert not jp.done

    def test_done_allows_whitespace(self):
        jp = JsonPrefix()
        for ch in "{}":
            jp.feed(ch)
        assert jp.done
        assert jp.feed(" ")
        assert jp.feed("\n")

    def test_done_rejects_non_whitespace(self):
        jp = JsonPrefix()
        for ch in "{}":
            jp.feed(ch)
        assert jp.done
        assert not jp.feed("x")

    def test_unicode_escape(self):
        jp = JsonPrefix()
        for ch in '{"s": "\\u0041"}':
            assert jp.feed(ch), f"Failed at {ch!r}"
        assert jp.done

    def test_invalid_unicode_escape(self):
        jp = JsonPrefix()
        jp.feed('{"s": "\\u')
        assert not jp.feed("g")  # 'g' is not hex

    def test_control_char_in_string(self):
        jp = JsonPrefix()
        jp.feed('"')
        assert not jp.feed("\x01")  # control chars not allowed


class TestContentText:
    def test_none(self):
        assert content_text(None) == ""

    def test_string(self):
        assert content_text("hello") == "hello"

    def test_list_of_text_parts(self):
        parts = [{"type": "text", "text": "hello "}, {"type": "text", "text": "world"}]
        assert content_text(parts) == "hello world"

    def test_list_with_input_text(self):
        parts = [{"type": "input_text", "text": "input"}]
        assert content_text(parts) == "input"

    def test_list_ignores_other_types(self):
        parts = [
            {"type": "text", "text": "keep"},
            {"type": "image", "text": "ignore"},
        ]
        assert content_text(parts) == "keep"

    def test_empty_list(self):
        assert content_text([]) == ""


class TestRenderChat:
    def test_simple_user_message(self):
        messages = [{"role": "user", "content": "hello"}]
        result = render_chat(messages, None, False)
        assert "<|im_start|>user" in result
        assert "hello" in result
        assert "<|im_start|>assistant" in result
        assert "<think>" in result  # thinking disabled adds empty think block

    def test_system_message(self):
        messages = [
            {"role": "system", "content": "be helpful"},
            {"role": "user", "content": "hi"},
        ]
        result = render_chat(messages, None, False)
        assert "be helpful" in result
        assert "hi" in result

    def test_developer_role_as_system(self):
        messages = [
            {"role": "developer", "content": "dev instructions"},
            {"role": "user", "content": "hi"},
        ]
        result = render_chat(messages, None, False)
        assert "dev instructions" in result

    def test_tools_section(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "test",
                    "description": "A test function",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
        messages = [{"role": "user", "content": "hi"}]
        result = render_chat(messages, tools, False)
        assert "# Tools" in result
        assert "test" in result

    def test_assistant_with_tool_calls(self):
        messages = [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "NYC"}',
                        }
                    }
                ],
            },
            {"role": "tool", "content": "sunny"},
        ]
        result = render_chat(messages, None, False)
        assert "get_weather" in result
        assert "sunny" in result

    def test_assistant_with_think_tag(self):
        messages = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "<think>reasoning</think>answer"},
        ]
        result = render_chat(messages, None, False)
        # The think content should be stripped from earlier turns
        assert "reasoning" not in result
        assert "answer" in result

    def test_enable_thinking(self):
        messages = [{"role": "user", "content": "hi"}]
        result = render_chat(messages, None, True)
        # When thinking enabled, no empty think block
        assert "<think>\n\n</think>" not in result

    def test_disable_thinking(self):
        messages = [{"role": "user", "content": "hi"}]
        result = render_chat(messages, None, False)
        assert "<think>\n\n</think>" in result

    def test_unsupported_role_raises(self):
        messages = [{"role": "unknown", "content": "hi"}]
        with pytest.raises(ValueError, match="unsupported message role"):
            render_chat(messages, None, False)

    def test_multiple_tool_responses(self):
        messages = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f1"}}]},
            {"role": "tool", "content": "r1"},
            {"role": "tool", "content": "r2"},
        ]
        result = render_chat(messages, None, False)
        assert "r1" in result
        assert "r2" in result


class TestRenderPlain:
    def test_chatml_style(self):
        messages = [{"role": "user", "content": "hi"}]
        result = render_plain(messages, "chatml")
        assert "<|im_start|>user" in result
        assert "hi" in result
        assert result.endswith("<|im_start|>assistant\n")

    def test_llama3_style(self):
        messages = [{"role": "user", "content": "hi"}]
        result = render_plain(messages, "llama3")
        assert "<|begin_of_text|>" in result
        assert "<|start_header_id|>user" in result
        assert "hi" in result

    def test_developer_maps_to_system(self):
        messages = [{"role": "developer", "content": "dev"}]
        result = render_plain(messages, "chatml")
        assert "system" in result
        assert "dev" in result

    def test_unsupported_role_raises(self):
        messages = [{"role": "tool", "content": "hi"}]
        with pytest.raises(ValueError, match="needs the qwen3 chat template"):
            render_plain(messages, "chatml")


class TestParseToolCalls:
    def test_single_call(self):
        text = '<tool_call>\n{"name": "test", "arguments": {"x": 1}}\n</tool_call>'
        calls = parse_tool_calls(text)
        assert len(calls) == 1
        assert calls[0]["function"]["name"] == "test"
        assert json.loads(calls[0]["function"]["arguments"]) == {"x": 1}

    def test_multiple_calls(self):
        text = """<tool_call>
{"name": "f1", "arguments": {}}
</tool_call>
<tool_call>
{"name": "f2", "arguments": {"y": 2}}
</tool_call>"""
        calls = parse_tool_calls(text)
        assert len(calls) == 2
        assert calls[0]["function"]["name"] == "f1"
        assert calls[1]["function"]["name"] == "f2"

    def test_invalid_json_skipped(self):
        text = "<tool_call>\n{invalid json}\n</tool_call>"
        calls = parse_tool_calls(text)
        assert len(calls) == 0

    def test_no_calls(self):
        text = "just some text without tool calls"
        calls = parse_tool_calls(text)
        assert len(calls) == 0

    def test_call_id_format(self):
        text = '<tool_call>\n{"name": "test"}\n</tool_call>'
        calls = parse_tool_calls(text)
        assert calls[0]["id"].startswith("call_")
        assert len(calls[0]["id"]) == 29  # "call_" + 24 hex chars

    def test_string_arguments(self):
        text = '<tool_call>\n{"name": "test", "arguments": "{\\"x\\": 1}"}\n</tool_call>'
        calls = parse_tool_calls(text)
        assert len(calls) == 1
        assert calls[0]["function"]["arguments"] == '{"x": 1}'

    def test_dict_arguments_converted_to_string(self):
        text = '<tool_call>\n{"name": "test", "arguments": {"x": 1}}\n</tool_call>'
        calls = parse_tool_calls(text)
        # Arguments should be a JSON string
        assert isinstance(calls[0]["function"]["arguments"], str)
        assert json.loads(calls[0]["function"]["arguments"]) == {"x": 1}


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
