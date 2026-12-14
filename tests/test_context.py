from __future__ import annotations

from app.agent.llm import LLMError
from app.context.builder import ContextBuilder, estimate_tokens
from app.memory.manager import MemoryManager
from app.memory.summarizer import Summarizer
from app.tracing.logger import TraceLogger
from app.types import Message, Session, ToolCall
from tests.fakes import ScriptedLLM, assert_valid_pairing, final


def make_session(
    messages: list[Message] | None = None,
    *,
    summary: str = "",
    summary_upto: int = 0,
) -> Session:
    return Session(
        id="s_test",
        title="测试窗口",
        created_at="2026-01-01T00:00:00+08:00",
        updated_at="2026-01-01T00:00:00+08:00",
        messages=messages or [],
        summary=summary,
        summary_upto=summary_upto,
    )


def user(text: str) -> Message:
    return Message(role="user", content=text)


def assistant(text: str) -> Message:
    return Message(role="assistant", content=text)


def tool_turn(index: int, city: str = "上海") -> list[Message]:
    return [
        user(f"问题{index}"),
        Message(
            role="assistant",
            content="",
            tool_calls=[
                ToolCall(
                    id=f"call_{index}",
                    name="weather",
                    args={"city": city},
                )
            ],
        ),
        Message(
            role="tool",
            content="晴 26C",
            tool_call_id=f"call_{index}",
            name="weather",
        ),
        assistant(f"答案{index}"),
    ]


def test_estimate_tokens_mixed_language():
    assert estimate_tokens("") == 0
    english = estimate_tokens("a" * 400)
    chinese = estimate_tokens("中" * 100)
    assert 80 <= english <= 130
    assert chinese >= 100


def test_build_places_system_summary_todos_and_window():
    session = make_session([user("你好"), assistant("你好，有什么可以帮你？")])
    session.todos = [
        {"id": 1, "text": "买牛奶", "done": False},
        {"id": 2, "text": "写周报", "done": True},
    ]
    session.summary = "用户之前问过天气"
    session.summary_upto = 0

    builder = ContextBuilder(max_context_tokens=10000, recent_messages=12)
    built = builder.build(
        session, text_mode=False, schemas=[]
    )
    contents = [message["content"] for message in built.messages]
    assert built.messages[0]["role"] == "system"
    assert any("当前未完成待办" in content and "买牛奶" in content for content in contents)
    assert not any("写周报" in content and "当前未完成" in content for content in contents)
    assert any("更早对话摘要" in content for content in contents)
    assert built.messages[-1]["content"] == "你好，有什么可以帮你？"
    assert built.estimated_tokens > 0


def test_old_messages_before_summary_upto_are_not_reinjected():
    session = make_session(
        [
            user("OLD-USER-MESSAGE"),
            assistant("OLD-ASSISTANT-ANSWER"),
            user("NEW-USER-MESSAGE"),
            assistant("NEW-ASSISTANT-ANSWER"),
        ],
        summary="旧内容已经压缩",
        summary_upto=2,
    )
    builder = ContextBuilder(max_context_tokens=10000, recent_messages=12)
    built = builder.build(session, text_mode=False, schemas=[])
    joined = "\n".join(message["content"] or "" for message in built.messages)
    assert "OLD-USER-MESSAGE" not in joined
    assert "OLD-ASSISTANT-ANSWER" not in joined
    assert "NEW-USER-MESSAGE" in joined
    assert "旧内容已经压缩" in joined


def test_window_preserves_tool_call_pairing():
    messages = [
        *tool_turn(1),
        *tool_turn(2),
        *tool_turn(3),
    ]
    session = make_session(messages)
    builder = ContextBuilder(max_context_tokens=10000, recent_messages=12)
    built = builder.build(session, text_mode=False, schemas=[])
    assert_valid_pairing(built.messages)
    assert session.messages[built.window_start].role == "user"


def test_context_recalls_previous_tool_result_for_followup():
    messages = [
        user("上海今天天气怎么样？"),
        Message(
            role="assistant",
            content="",
            tool_calls=[
                ToolCall(
                    id="call_1",
                    name="weather",
                    args={"city": "上海"},
                )
            ],
        ),
        Message(
            role="tool",
            content="上海今天晴 26C",
            tool_call_id="call_1",
            name="weather",
        ),
        assistant("上海今天晴，26 度。"),
        user("那明天呢？"),
    ]
    session = make_session(messages)
    builder = ContextBuilder(max_context_tokens=10000, recent_messages=12)
    built = builder.build(session, text_mode=False, schemas=[])
    joined = "\n".join(message["content"] or "" for message in built.messages)
    assert "上海今天晴 26C" in joined
    assert "那明天呢？" in joined
    assert built.messages[-1]["content"] == "那明天呢？"


def test_long_tool_output_is_truncated_in_context():
    messages = [
        user("读一下长文档"),
        Message(
            role="assistant",
            content="",
            tool_calls=[
                ToolCall(
                    id="call_1",
                    name="read_docs",
                    args={"action": "read", "path": "long.md"},
                )
            ],
        ),
        Message(
            role="tool",
            content="X" * 5000,
            tool_call_id="call_1",
            name="read_docs",
        ),
        assistant("读完了"),
    ]
    session = make_session(messages)
    builder = ContextBuilder(max_context_tokens=10000, recent_messages=12)
    built = builder.build(session, text_mode=False, schemas=[])
    tool_messages = [
        message for message in built.messages if message["role"] == "tool"
    ]
    assert len(tool_messages) == 1
    assert len(tool_messages[0]["content"]) <= 2000 + len("\n...[truncated]...")


def test_tight_budget_uses_last_two_turns_and_shorter_tool_output():
    messages = [*tool_turn(1), *tool_turn(2), *tool_turn(3)]
    messages[10].content = "Y" * 5000
    session = make_session(messages)
    builder = ContextBuilder(max_context_tokens=300, recent_messages=12)
    built = builder.build(session, text_mode=False, schemas=[])
    assert session.messages[built.window_start].role == "user"
    tool_messages = [
        message for message in built.messages if message["role"] == "tool"
    ]
    for message in tool_messages:
        assert len(message["content"]) <= 800 + len("\n...[truncated]...")


def test_should_compact_on_message_count_and_safe_cutoff():
    messages: list[Message] = []
    for index in range(25):
        messages.extend(tool_turn(index))
    session = make_session(messages)

    builder = ContextBuilder(max_context_tokens=1_000_000, recent_messages=12)
    assert builder.should_compact(session, text_mode=False, schemas=[]) is True

    cutoff = builder.safe_cutoff(session, keep_user_turns=2)
    assert cutoff > 0
    assert session.messages[cutoff].role == "user"


def test_memory_manager_compacts_with_llm():
    messages = [*tool_turn(1), *tool_turn(2), *tool_turn(3), *tool_turn(4)]
    session = make_session(messages)
    builder = ContextBuilder(max_context_tokens=300, recent_messages=12)
    llm = ScriptedLLM([final("这是合并后的摘要")])
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        trace = TraceLogger(Path(tmp) / "trace.jsonl", session.id)
        memory = MemoryManager(builder, Summarizer(llm), trace)
        changed = memory.maybe_compact(session, text_mode=False, schemas=[])
        assert changed is True
        assert session.summary == "这是合并后的摘要"
        assert session.summary_upto > 0
        assert session.messages[session.summary_upto].role == "user"
        events = TraceLogger.read_tail(trace.path, 10)
        assert any(event["kind"] == "compaction" for event in events)


def test_memory_manager_falls_back_when_llm_fails():
    messages = [*tool_turn(1), *tool_turn(2), *tool_turn(3), *tool_turn(4)]
    session = make_session(messages)
    builder = ContextBuilder(max_context_tokens=300, recent_messages=12)
    llm = ScriptedLLM([LLMError("summary failed")])
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        from pathlib import Path

        trace = TraceLogger(Path(tmp) / "trace.jsonl", session.id)
        memory = MemoryManager(builder, Summarizer(llm), trace)
        changed = memory.maybe_compact(session, text_mode=False, schemas=[])
        assert changed is True
        assert session.summary
        assert "更早内容已省略" in session.summary or "用户" in session.summary


def test_no_compaction_when_context_is_small():
    session = make_session([*tool_turn(1)])
    builder = ContextBuilder(max_context_tokens=100000, recent_messages=12)
    llm = ScriptedLLM([])
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        from pathlib import Path

        trace = TraceLogger(Path(tmp) / "trace.jsonl", session.id)
        memory = MemoryManager(builder, Summarizer(llm), trace)
        assert memory.maybe_compact(session, text_mode=False, schemas=[]) is False