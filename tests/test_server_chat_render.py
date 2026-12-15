"""Tests for server.py pure chat-rendering and Responses-API translation functions.

These cover render_chat, render_plain, item_text, responses_input_to_messages and
responses_to_chat — the template/translation layer that has no hardware dependency.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from server import (
    ApiError,
    item_text,
    render_chat,
    render_plain,
    responses_input_to_messages,
    responses_to_chat,
)


class TestItemText:
    def test_none(self):
        assert item_text(None, "x") == ""

    def test_string(self):
        assert item_text("hello", "x") == "hello"

    def test_list_of_text_parts(self):
        parts = [
            {"type": "input_text", "text": "a"},
            {"type": "output_text", "text": "b"},
            {"type": "text", "text": "c"},
            {"type": "summary_text", "text": "d"},
            {"type": "reasoning_text", "text": "e"},
        ]
        assert item_text(parts, "x") == "abcde"

    def test_refusal_part(self):
        assert item_text([{"type": "refusal", "refusal": "no"}], "x") == "no"

    def test_non_list_raises(self):
        with pytest.raises(ValueError, match="content must be a string or a list"):
            item_text(42, "x")

    def test_unsupported_part_type_raises(self):
        with pytest.raises(ValueError, match="content part type 'image' is not supported"):
            item_text([{"type": "image"}], "x")


class TestRenderChat:
    def test_simple_user_message(self):
        result = render_chat([{"role": "user", "content": "hi"}], None, False)
        assert "<|im_start|>user\nhi<|im_end|>\n" in result
        assert result.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")

    def test_system_message(self):
        result = render_chat(
            [{"role": "system", "content": "be nice"}, {"role": "user", "content": "hi"}],
            None,
            False,
        )
        assert result.startswith("<|im_start|>system\nbe nice<|im_end|>\n")

    def test_developer_role_treated_as_system(self):
        result = render_chat(
            [{"role": "developer", "content": "sys"}, {"role": "user", "content": "hi"}],
            None,
            False,
        )
        assert "<|im_start|>system\nsys<|im_end|>\n" in result

    def test_tools_added(self):
        tools = [{"type": "function", "function": {"name": "f", "parameters": {}}}]
        result = render_chat([{"role": "user", "content": "hi"}], tools, False)
        assert "# Tools" in result
        assert "<tools>" in result
        assert '"name": "f"' in result

    def test_tools_with_system(self):
        tools = [{"type": "function", "function": {"name": "f"}}]
        result = render_chat(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
            tools,
            False,
        )
        assert "sys" in result
        assert "# Tools" in result

    def test_assistant_with_tool_calls(self):
        msgs = [
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "f", "arguments": '{"x": 1}'}}],
            },
        ]
        result = render_chat(msgs, None, False)
        assert '<tool_call>\n{"name": "f", "arguments": {"x": 1}}\n</tool_call>' in result

    def test_assistant_tool_calls_dict_args(self):
        msgs = [
            {
                "role": "assistant",
                "content": "thinking",
                "tool_calls": [{"function": {"name": "g", "arguments": {"a": 2}}}],
            },
        ]
        result = render_chat(msgs, None, False)
        assert '"arguments": {"a": 2}' in result

    def test_tool_role_grouped(self):
        msgs = [
            {"role": "user", "content": "q"},
            {"role": "tool", "tool_call_id": "1", "content": "result1"},
            {"role": "tool", "tool_call_id": "2", "content": "result2"},
        ]
        result = render_chat(msgs, None, False)
        assert "<tool_response>\nresult1\n</tool_response>" in result
        assert "<tool_response>\nresult2\n</tool_response>" in result

    def test_assistant_think_tag_stripped(self):
        msgs = [{"role": "assistant", "content": "<think>reasoning</think>\nanswer"}]
        result = render_chat(msgs, None, False)
        assert "answer" in result
        assert "reasoning" not in result

    def test_unsupported_role_raises(self):
        with pytest.raises(ValueError, match="unsupported message role"):
            render_chat([{"role": "unknown", "content": "x"}], None, False)

    def test_enable_thinking_true(self):
        result = render_chat([{"role": "user", "content": "hi"}], None, True)
        assert result.endswith("<|im_start|>assistant\n")
        assert "<think>" not in result.split("<|im_start|>assistant\n")[-1]

    def test_content_text_list(self):
        msgs = [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]
        result = render_chat(msgs, None, False)
        assert "hello" in result


class TestRenderPlain:
    def test_chatml_style(self):
        result = render_plain([{"role": "user", "content": "hi"}], "chatml")
        assert "<|im_start|>user\nhi<|im_end|>\n" in result
        assert result.endswith("<|im_start|>assistant\n")

    def test_llama3_style(self):
        result = render_plain([{"role": "user", "content": "hi"}], "llama3")
        assert "<|begin_of_text|>" in result
        assert "<|start_header_id|>user<|end_header_id|>" in result
        assert result.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n")

    def test_developer_maps_to_system(self):
        result = render_plain([{"role": "developer", "content": "sys"}], "chatml")
        assert "<|im_start|>system\nsys<|im_end|>\n" in result

    def test_unsupported_role_raises(self):
        with pytest.raises(ValueError, match="needs the qwen3 chat template"):
            render_plain([{"role": "tool", "content": "x"}], "chatml")


class TestResponsesInputToMessages:
    def test_none_input(self):
        assert responses_input_to_messages(None) == []

    def test_string_input(self):
        assert responses_input_to_messages("hello") == [{"role": "user", "content": "hello"}]

    def test_non_list_non_string_raises(self):
        with pytest.raises(ApiError):
            responses_input_to_messages(42)

    def test_message_item(self):
        items = [{"type": "message", "role": "user", "content": "hi"}]
        assert responses_input_to_messages(items) == [{"role": "user", "content": "hi"}]

    def test_message_without_type_uses_role(self):
        items = [{"role": "user", "content": "hi"}]
        assert responses_input_to_messages(items) == [{"role": "user", "content": "hi"}]

    def test_unsupported_role_raises(self):
        with pytest.raises(ApiError, match="unsupported role"):
            responses_input_to_messages([{"type": "message", "role": "tool", "content": "x"}])

    def test_function_call_item(self):
        items = [{"type": "function_call", "name": "f", "arguments": '{"a":1}', "call_id": "c1"}]
        msgs = responses_input_to_messages(items)
        assert len(msgs) == 1
        assert msgs[0]["role"] == "assistant"
        assert msgs[0]["tool_calls"][0]["function"]["name"] == "f"

    def test_function_call_attaches_to_previous_assistant(self):
        items = [
            {"type": "message", "role": "assistant", "content": "let me call"},
            {"type": "function_call", "name": "f", "arguments": "{}", "call_id": "c1"},
        ]
        msgs = responses_input_to_messages(items)
        assert len(msgs) == 1
        assert len(msgs[0]["tool_calls"]) == 1

    def test_function_call_output_item(self):
        items = [{"type": "function_call_output", "call_id": "c1", "output": "result"}]
        msgs = responses_input_to_messages(items)
        assert msgs[0]["role"] == "tool"
        assert msgs[0]["content"] == "result"

    def test_reasoning_item_skipped(self):
        items = [
            {"type": "reasoning", "summary": []},
            {"type": "message", "role": "user", "content": "hi"},
        ]
        msgs = responses_input_to_messages(items)
        assert len(msgs) == 1
        assert msgs[0]["role"] == "user"

    def test_unsupported_item_type_raises(self):
        with pytest.raises(ApiError, match="item type"):
            responses_input_to_messages([{"type": "unknown_item"}])

    def test_non_dict_item_raises(self):
        with pytest.raises(ApiError, match="must be an object"):
            responses_input_to_messages(["not a dict"])


class TestResponsesToChat:
    def test_basic_translation(self):
        p = {"input": "hello"}
        q, _ = responses_to_chat(p, [])
        assert q["messages"] == [{"role": "user", "content": "hello"}]
        assert q["_force_tool"] is True
        assert q["tool_choice"] == "auto"

    def test_instructions_become_system(self):
        p = {"input": "hi", "instructions": "be helpful"}
        q, _ = responses_to_chat(p, [])
        assert q["messages"][0]["role"] == "system"
        assert "be helpful" in q["messages"][0]["content"]

    def test_empty_input_raises(self):
        with pytest.raises(ApiError, match="at least one message"):
            responses_to_chat({"input": []}, [])

    def test_tools_filtered_to_function_type(self):
        p = {
            "input": "hi",
            "tools": [
                {"type": "function", "function": {"name": "f"}},
                {"type": "web_search"},
            ],
        }
        q, _ = responses_to_chat(p, [])
        assert len(q["tools"]) == 1
        assert q["tools"][0]["function"]["name"] == "f"

    def test_tool_choice_dict_function(self):
        p = {"input": "hi", "tool_choice": {"type": "function", "name": "f"}}
        q, _ = responses_to_chat(p, [])
        assert q["tool_choice"] == {"type": "function", "function": {"name": "f"}}

    def test_tool_choice_unsupported_raises(self):
        with pytest.raises(ApiError, match="unsupported tool_choice"):
            responses_to_chat({"input": "hi", "tool_choice": "bogus"}, [])

    def test_max_output_tokens_mapped(self):
        p = {"input": "hi", "max_output_tokens": 100}
        q, _ = responses_to_chat(p, [])
        assert q["max_tokens"] == 100

    def test_json_object_format(self):
        p = {"input": "hi", "text": {"format": {"type": "json_object"}}}
        q, _ = responses_to_chat(p, [])
        assert q["response_format"] == {"type": "json_object"}

    def test_json_schema_format(self):
        p = {
            "input": "hi",
            "text": {"format": {"type": "json_schema", "name": "s", "schema": {"type": "object"}}},
        }
        q, _ = responses_to_chat(p, [])
        assert q["response_format"]["type"] == "json_schema"

    def test_unsupported_format_raises(self):
        with pytest.raises(ApiError, match=r"unsupported text.format type"):
            responses_to_chat({"input": "hi", "text": {"format": {"type": "xml"}}}, [])

    def test_reasoning_effort_controls_thinking(self):
        p = {"input": "hi", "reasoning": {"effort": "high"}}
        q, _ = responses_to_chat(p, [])
        assert q["chat_template_kwargs"]["enable_thinking"] is True

    def test_reasoning_none_disables_thinking(self):
        p = {"input": "hi", "reasoning": {"effort": "none"}}
        q, _ = responses_to_chat(p, [])
        assert q["chat_template_kwargs"]["enable_thinking"] is False

    def test_history_prepended(self):
        history = [{"role": "user", "content": "old"}]
        _, conv = responses_to_chat({"input": "new"}, history)
        assert conv[0]["content"] == "old"
        assert conv[1]["content"] == "new"

    def test_sampling_params_passed_through(self):
        p = {"input": "hi", "temperature": 0.5, "top_p": 0.9, "seed": 7, "stop": ["x"]}
        q, _ = responses_to_chat(p, [])
        assert q["temperature"] == 0.5
        assert q["top_p"] == 0.9
        assert q["seed"] == 7
        assert q["stop"] == ["x"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
