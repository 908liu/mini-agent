from __future__ import annotations

import json

from app.agent.parser import parse
from app.types import LLMResponse, LLMToolCall
from tests.fakes import (
    empty,
    fence_final,
    fence_tool,
    native,
    native_raw,
    react_final,
    react_tool,
)

CALC_SCHEMA = {
    "type": "object",
    "properties": {"expression": {"type": "string"}},
    "required": ["expression"],
}


def test_native_single_call():
    turn = parse(native(("weather", {"city": "上海"}), content="需要查天气"))
    assert turn.parse_mode == "native"
    assert turn.thought == "需要查天气"
    assert len(turn.tool_calls) == 1
    assert turn.tool_calls[0].name == "weather"
    assert turn.tool_calls[0].args == {"city": "上海"}
    assert turn.final_text is None


def test_native_multiple_calls_and_missing_id():
    response = LLMResponse(
        content="",
        tool_calls=[
            LLMToolCall(id="", name="weather", arguments='{"city":"北京"}'),
            LLMToolCall(id="", name="calculator", arguments='{"expression":"1+1"}'),
        ],
    )
    turn = parse(response)
    assert [call.name for call in turn.tool_calls] == ["weather", "calculator"]
    assert len({call.id for call in turn.tool_calls}) == 2


def test_native_bad_arguments_are_kept_for_observation():
    turn = parse(native_raw("weather", "{not json"))
    assert turn.tool_calls[0].args_error
    assert turn.tool_calls[0].args == {}


def test_native_takes_precedence_over_text_fence():
    response = native(("calculator", {"expression": "1+1"}), content="""
```json
{"tool": "weather", "args": {"city": "上海"}}
```
""")
    turn = parse(response)
    assert turn.parse_mode == "native"
    assert turn.tool_calls[0].name == "calculator"


def test_json_fenced_tool():
    turn = parse(fence_tool("weather", {"city": "上海"}, thought="查天气"))
    assert turn.parse_mode == "json"
    assert turn.thought == "查天气"
    assert turn.tool_calls[0].name == "weather"
    assert turn.tool_calls[0].args == {"city": "上海"}
    assert turn.raw_text.startswith("```json")


def test_json_fenced_final():
    turn = parse(fence_final("明天多云", thought="已完成查询"))
    assert turn.parse_mode == "json"
    assert turn.final_text == "明天多云"
    assert turn.tool_calls == []


def test_json_multiple_fenced_calls():
    content = (
        '```json\n{"tool":"weather","args":{"city":"上海"}}\n```\n'
        '```json\n{"tool":"todo","args":{"action":"list"}}\n```'
    )
    turn = parse(LLMResponse(content=content))
    assert turn.parse_mode == "json"
    assert [call.name for call in turn.tool_calls] == ["weather", "todo"]
    assert len({call.id for call in turn.tool_calls}) == 2


def test_json_action_alias():
    content = json.dumps(
        {"action": "calculator", "action_input": '{"expression":"2*3"}'}
    )
    turn = parse(LLMResponse(content=content))
    assert turn.tool_calls[0].name == "calculator"
    assert turn.tool_calls[0].args == {"expression": "2*3"}


def test_json_tool_calls_list():
    content = json.dumps(
        {
            "tool_calls": [
                {"name": "weather", "arguments": {"city": "北京"}},
                {"name": "todo", "arguments": {"action": "list"}},
            ]
        }
    )
    turn = parse(LLMResponse(content=content))
    assert len(turn.tool_calls) == 2


def test_react_tool():
    turn = parse(react_tool("weather", {"city": "上海"}, thought="查一下"))
    assert turn.parse_mode == "react"
    assert turn.thought == "查一下"
    assert turn.tool_calls[0].name == "weather"
    assert turn.tool_calls[0].args == {"city": "上海"}


def test_react_final():
    turn = parse(react_final("已经完成", thought="收尾"))
    assert turn.parse_mode == "react"
    assert turn.final_text == "已经完成"
    assert turn.thought == "收尾"


def test_react_action_input_bare_string_coerced_for_single_string_arg():
    response = LLMResponse(
        content="Thought: 算一下\nAction: calculator\nAction Input: 1+2"
    )
    turn = parse(response, tools={"calculator": CALC_SCHEMA})
    assert turn.tool_calls[0].args == {"expression": "1+2"}


def test_bad_json_action_is_parse_error():
    turn = parse(LLMResponse(content='{"tool": "weather",}'))
    assert turn.parse_mode == "json"
    assert turn.parse_error
    assert turn.final_text is None


def test_empty_response():
    turn = parse(empty())
    assert turn.parse_mode == "empty"
    assert turn.parse_error


def test_plain_text_is_final():
    turn = parse(LLMResponse(content="直接回答，不需要工具。"))
    assert turn.parse_mode == "plain"
    assert turn.final_text == "直接回答，不需要工具。"


def test_unknown_tool_in_explicit_action_is_still_a_call():
    turn = parse(
        LLMResponse(
            content=json.dumps({"tool": "missing", "args": {}})
        )
    )
    assert turn.tool_calls[0].name == "missing"