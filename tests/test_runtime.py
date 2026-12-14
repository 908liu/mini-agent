from __future__ import annotations

from app.agent.llm import LLMError, ToolsUnsupportedError
from app.agent.prompts import EMPTY_RESPONSE_MESSAGE
from tests.fakes import (
    assert_valid_pairing,
    empty,
    fence_tool,
    final,
    native,
)


def test_direct_answer_without_tools(runtime_factory, manager):
    runtime, llm = runtime_factory([final("你好，我在。")])
    session = manager.create("窗口1")

    result = runtime.run(session, "你好")

    assert result.stopped_reason == "final"
    assert result.final_text == "你好，我在。"
    assert result.llm_calls == 1
    assert result.tool_calls == 0
    assert llm.requests[0]["tools"] is not None
    assert session.messages[-1].role == "assistant"
    assert session.messages[-1].content == "你好，我在。"
    llm.assert_consumed()

    loaded = manager.load(session.id)[0]
    assert loaded.messages[-1].content == "你好，我在。"


def test_single_tool_call_then_final(runtime_factory, manager):
    runtime, llm = runtime_factory(
        [
            native(("calculator", {"expression": "1+1"})),
            final("答案是 2"),
        ]
    )
    session = manager.create("窗口1")

    result = runtime.run(session, "1+1 等于几？")

    assert result.stopped_reason == "final"
    assert result.final_text == "答案是 2"
    assert result.llm_calls == 2
    assert result.tool_calls == 1

    second_messages = llm.requests[1]["messages"]
    tool_messages = [
        message for message in second_messages if message["role"] == "tool"
    ]
    assert len(tool_messages) == 1
    assert tool_messages[0]["tool_call_id"] == "call_0"
    assert '"result": "2"' in tool_messages[0]["content"]

    assert any(message.role == "tool" for message in session.messages)
    assert session.messages[-1].content == "答案是 2"
    assert_valid_pairing([message.to_wire() for message in session.messages])
    llm.assert_consumed()


def test_multi_step_tool_chain(runtime_factory, manager):
    runtime, llm = runtime_factory(
        [
            native(("search", {"query": "周报"})),
            native(
                (
                    "read_docs",
                    {
                        "action": "read",
                        "path": "weekly_report_template.md",
                    },
                )
            ),
            final("模板包含本周完成、数据、风险和下周计划。"),
        ]
    )
    session = manager.create("窗口1")

    result = runtime.run(session, "帮我找周报模板并总结")

    assert result.stopped_reason == "final"
    assert result.llm_calls == 3
    assert result.tool_calls == 2
    assert "模板" in result.final_text
    llm.assert_consumed()


def test_multiple_tool_calls_in_one_turn_keep_order(runtime_factory, manager):
    runtime, llm = runtime_factory(
        [
            native(
                ("weather", {"city": "上海"}),
                ("todo", {"action": "add", "text": "买牛奶"}),
            ),
            final("已经查天气并记下待办。"),
        ]
    )
    session = manager.create("窗口1")

    result = runtime.run(session, "查上海天气，并记待办买牛奶")

    assert result.tool_calls == 2
    tool_messages = [
        message for message in session.messages if message.role == "tool"
    ]
    assert [message.tool_call_id for message in tool_messages] == [
        "call_0",
        "call_1",
    ]
    assert session.todos[0]["text"] == "买牛奶"
    assert_valid_pairing([message.to_wire() for message in session.messages])
    llm.assert_consumed()


def test_max_iterations_stops_without_dangling_tool_calls(
    runtime_factory, manager, config
):
    config.max_iterations = 2
    runtime, llm = runtime_factory(
        [
            native(("weather", {"city": "上海"})),
            native(("weather", {"city": "北京"})),
        ]
    )
    session = manager.create("窗口1")

    result = runtime.run(session, "一直查天气")

    assert result.stopped_reason == "max_iterations"
    assert result.llm_calls == 2
    assert result.tool_calls == 2
    assert "最大工具调用轮次" in result.final_text
    assert session.messages[-1].role == "assistant"
    assert_valid_pairing([message.to_wire() for message in session.messages])
    llm.assert_consumed()


def test_max_iterations_one_executes_tool_then_falls_back(
    runtime_factory, manager, config
):
    config.max_iterations = 1
    runtime, llm = runtime_factory(
        [native(("calculator", {"expression": "1+1"}))]
    )
    session = manager.create("窗口1")

    result = runtime.run(session, "算一下")

    assert result.stopped_reason == "max_iterations"
    assert result.tool_calls == 1
    assert any(message.role == "tool" for message in session.messages)
    assert session.messages[-1].role == "assistant"
    assert_valid_pairing([message.to_wire() for message in session.messages])
    llm.assert_consumed()


def test_unknown_tool_error_is_recoverable(runtime_factory, manager):
    runtime, llm = runtime_factory(
        [native(("missing_tool", {})), final("我换用已有工具。")]
    )
    session = manager.create("窗口1")

    result = runtime.run(session, "用不存在的工具")

    assert result.stopped_reason == "final"
    tool_message = next(
        message for message in session.messages if message.role == "tool"
    )
    assert tool_message.content.startswith("ERROR unknown_tool")
    second_messages = llm.requests[1]["messages"]
    assert any(
        message["role"] == "tool"
        and "unknown_tool" in message["content"]
        for message in second_messages
    )
    llm.assert_consumed()


def test_invalid_tool_arguments_are_recoverable(runtime_factory, manager):
    runtime, llm = runtime_factory(
        [native(("weather", {})), final("请提供城市。")]
    )
    session = manager.create("窗口1")

    result = runtime.run(session, "查天气")

    assert result.stopped_reason == "final"
    tool_message = next(
        message for message in session.messages if message.role == "tool"
    )
    assert tool_message.content.startswith("ERROR validation_error")
    llm.assert_consumed()


def test_empty_response_triggers_one_retry(runtime_factory, manager):
    runtime, llm = runtime_factory([empty(), final("重试成功")])
    session = manager.create("窗口1")

    result = runtime.run(session, "在吗")

    assert result.stopped_reason == "final"
    assert result.final_text == "重试成功"
    assert result.llm_calls == 2
    assert any(
        "无法解析" in message["content"]
        for message in llm.requests[1]["messages"]
        if message["role"] == "user"
    )
    llm.assert_consumed()


def test_empty_response_after_retry_returns_friendly_message(
    runtime_factory, manager
):
    runtime, llm = runtime_factory([empty(), empty()])
    session = manager.create("窗口1")

    result = runtime.run(session, "在吗")

    assert result.stopped_reason == "final"
    assert result.final_text == EMPTY_RESPONSE_MESSAGE
    assert result.llm_calls == 2
    llm.assert_consumed()


def test_llm_error_is_reported_and_session_is_saved(runtime_factory, manager):
    runtime, llm = runtime_factory([LLMError("boom")])
    session = manager.create("窗口1")

    result = runtime.run(session, "你好")

    assert result.stopped_reason == "error"
    assert "boom" in result.final_text
    assert session.messages[-1].role == "user"
    loaded = manager.load(session.id)[0]
    assert loaded.messages[-1].content == "你好"


def test_text_protocol_mode(runtime_factory, manager, config):
    config.protocol = "text"
    runtime, llm = runtime_factory(
        [
            fence_tool("calculator", {"expression": "2+2"}),
            final("4"),
        ]
    )
    session = manager.create("窗口1")

    result = runtime.run(session, "2+2")

    assert result.stopped_reason == "final"
    assert result.final_text == "4"
    assert llm.requests[0]["tools"] is None
    system_contents = [
        message["content"]
        for message in llm.requests[0]["messages"]
        if message["role"] == "system"
    ]
    assert any("文本协议" in content for content in system_contents)

    assert all(message.role != "tool" for message in session.messages)
    observations = [
        message
        for message in session.messages
        if message.meta.get("kind") == "tool_observation"
    ]
    assert len(observations) == 1
    assert "[Tool Result: calculator]" in observations[0].content
    assert any(
        message.role == "assistant" and "```json" in message.content
        for message in session.messages
    )
    llm.assert_consumed()


def test_auto_falls_back_when_provider_rejects_tools(
    runtime_factory, manager, config
):
    config.protocol = "auto"
    runtime, llm = runtime_factory(
        [
            ToolsUnsupportedError("provider rejected tools"),
            fence_tool("calculator", {"expression": "2+2"}),
            final("4"),
        ]
    )
    session = manager.create("窗口1")

    result = runtime.run(session, "2+2")

    assert result.stopped_reason == "final"
    assert result.final_text == "4"
    assert llm.requests[0]["tools"] is not None
    assert llm.requests[1]["tools"] is None
    assert any(
        "文本协议" in message["content"]
        for message in llm.requests[1]["messages"]
        if message["role"] == "system"
    )
    llm.assert_consumed()


def test_native_mode_does_not_fall_back(runtime_factory, manager, config):
    config.protocol = "native"
    runtime, llm = runtime_factory(
        [ToolsUnsupportedError("provider rejected tools")]
    )
    session = manager.create("窗口1")

    result = runtime.run(session, "你好")

    assert result.stopped_reason == "error"
    assert "provider rejected tools" in result.error


def test_second_turn_sees_previous_conversation(runtime_factory, manager):
    runtime, llm = runtime_factory(
        [final("第一轮回答"), final("第二轮回答")]
    )
    session = manager.create("窗口1")

    runtime.run(session, "第一轮问题")
    runtime.run(session, "第二轮问题")

    second_request = "\n".join(
        message["content"] or ""
        for message in llm.requests[1]["messages"]
    )
    assert "第一轮问题" in second_request
    assert "第一轮回答" in second_request
    llm.assert_consumed()


def test_followup_with_tool_uses_previous_tool_result(
    runtime_factory, manager
):
    runtime, llm = runtime_factory(
        [
            native(("weather", {"city": "上海"})),
            final("上海今天晴，26 度。"),
            native(("weather", {"city": "上海", "date": "tomorrow"})),
            final("上海明天多云。"),
        ]
    )
    session = manager.create("窗口1")

    runtime.run(session, "上海今天天气怎么样？")
    runtime.run(session, "那明天呢？")

    second_turn_request = "\n".join(
        message["content"] or ""
        for message in llm.requests[2]["messages"]
    )
    assert "上海今天晴，26 度。" in second_turn_request
    assert "mock weather data" in second_turn_request
    assert "那明天呢？" in second_turn_request
    tool_calls = [
        message
        for message in session.messages
        if message.role == "tool"
    ]
    assert len(tool_calls) == 2
    llm.assert_consumed()


def test_two_windows_do_not_share_context_or_todos(
    runtime_factory, manager
):
    runtime, llm = runtime_factory(
        [
            native(("weather", {"city": "上海"})),
            native(("todo", {"action": "add", "text": "买牛奶"})),
            final("窗口1完成"),
            native(("todo", {"action": "add", "text": "发周报"})),
            final("窗口2完成"),
        ]
    )
    window1 = manager.create("查天气")
    window2 = manager.create("写周报")

    runtime.run(window1, "查上海天气，并记待办买牛奶")
    runtime.run(window2, "帮我写周报，并记待办发周报")

    assert [todo["text"] for todo in window1.todos] == ["买牛奶"]
    assert [todo["text"] for todo in window2.todos] == ["发周报"]

    window2_request = "\n".join(
        message["content"] or ""
        for message in llm.requests[3]["messages"]
    )
    assert "买牛奶" not in window2_request
    assert "上海" not in window2_request
    llm.assert_consumed()


def test_echo_shows_tool_trace_and_optional_thought(
    runtime_factory, manager, config
):
    config.show_thought = True
    lines: list[str] = []
    runtime, llm = runtime_factory(
        [
            native(
                ("calculator", {"expression": "1+1"}),
                content="先算一下",
            ),
            final("2"),
        ],
        echo=lines.append,
    )
    session = manager.create("窗口1")

    runtime.run(session, "算一下")

    assert any(line.startswith("[tool] calculator") for line in lines)
    assert any(line.startswith("[result:ok]") for line in lines)
    assert any(line.startswith("[thought] 先算一下") for line in lines)
    llm.assert_consumed()


def test_empty_user_input_does_not_call_llm(runtime_factory, manager):
    runtime, llm = runtime_factory([])
    session = manager.create("窗口1")

    result = runtime.run(session, "   ")

    assert result.stopped_reason == "error"
    assert result.llm_calls == 0
    assert session.messages == []