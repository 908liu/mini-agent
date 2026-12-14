from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.tools import build_default_registry
from app.tools.registry import ToolRegistry, ToolSpec
from app.types import Session, ToolCall, ToolContext


def make_session(sid: str = "s_test") -> Session:
    return Session(
        id=sid,
        title="test",
        created_at="2026-01-01T00:00:00+08:00",
        updated_at="2026-01-01T00:00:00+08:00",
    )


def make_context(tmp_path: Path, session: Session | None = None) -> ToolContext:
    docs = tmp_path / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "guide.md").write_text("# Guide\n\nhello docs\n", encoding="utf-8")
    (docs / "notes.txt").write_text("plain notes", encoding="utf-8")
    (docs / "secret.bin").write_bytes(b"\x00\x01")
    (docs / "long.md").write_text("A" * 5000, encoding="utf-8")
    return ToolContext(session=session or make_session(), docs_root=docs)


@pytest.fixture
def registry():
    return build_default_registry()


def call(registry: ToolRegistry, ctx: ToolContext, name: str, args: dict):
    return registry.execute(ToolCall(id="call_1", name=name, args=args), ctx)


def test_default_tools_and_schemas(registry):
    assert set(registry.names()) == {
        "calculator",
        "search",
        "weather",
        "todo",
        "read_docs",
    }
    schemas = registry.schemas()
    assert len(schemas) == 5
    for schema in schemas:
        assert schema["type"] == "function"
        assert schema["function"]["parameters"]["type"] == "object"
        assert schema["function"]["description"]


def test_duplicate_registration_is_rejected(registry):
    with pytest.raises(ValueError):
        registry.register(
            ToolSpec(
                name="calculator",
                description="dup",
                parameters={"type": "object"},
                handler=lambda args, ctx: "x",
            )
        )


def test_unknown_tool(registry, tmp_path):
    result = call(registry, make_context(tmp_path), "missing", {})
    assert not result.ok
    assert result.error_type == "unknown_tool"
    assert "calculator" in result.content


def test_calculator_valid(registry, tmp_path):
    ctx = make_context(tmp_path)
    result = call(registry, ctx, "calculator", {"expression": "2 + 3 * 4"})
    assert result.ok
    assert json.loads(result.content)["result"] == "14"

    assert json.loads(
        call(registry, ctx, "calculator", {"expression": "sqrt(9)"}).content
    )["result"] == "3"
    assert json.loads(
        call(registry, ctx, "calculator", {"expression": "2**10"}).content
    )["result"] == "1024"


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os')",
        "open('x')",
        "'abc'",
        "2 ** 1000",
        "1 / 0",
        "True + 1",
        "x + 1",
    ],
)
def test_calculator_rejects_unsafe_or_invalid(registry, tmp_path, expression):
    result = call(
        registry, make_context(tmp_path), "calculator", {"expression": expression}
    )
    assert not result.ok
    assert result.error_type == "calculator_error"


def test_search_ranks_and_handles_empty(registry, tmp_path):
    ctx = make_context(tmp_path)
    result = call(registry, ctx, "search", {"query": "周报"})
    payload = json.loads(result.content)
    assert payload["results"]
    assert payload["results"][0]["title"] == "周报模板与写作要点"

    empty_result = call(registry, ctx, "search", {"query": "完全不存在的主题xyz"})
    empty_payload = json.loads(empty_result.content)
    assert empty_payload["results"] == []
    assert "hint" in empty_payload


def test_weather_today_tomorrow_alias_and_unknown(registry, tmp_path):
    ctx = make_context(tmp_path)
    today = json.loads(
        call(registry, ctx, "weather", {"city": "上海"}).content
    )
    assert today["date"] == "today"
    assert today["is_mock"] is True

    tomorrow = json.loads(
        call(
            registry,
            ctx,
            "weather",
            {"city": "Shanghai", "date": "tomorrow"},
        ).content
    )
    assert tomorrow["date"] == "tomorrow"
    assert tomorrow["canonical_city"] == "上海"

    unknown = json.loads(
        call(registry, ctx, "weather", {"city": "拉萨"}).content
    )
    assert unknown["is_mock"] is True
    assert "unknown city" in unknown["note"]

    bad_date = call(
        registry, ctx, "weather", {"city": "上海", "date": "not-a-date"}
    )
    assert not bad_date.ok
    assert bad_date.error_type == "weather_error"


def test_todo_crud_and_session_isolation(registry, tmp_path):
    ctx = make_context(tmp_path)
    added = call(
        registry, ctx, "todo", {"action": "add", "text": "周五交周报"}
    )
    assert added.ok
    todo_id = json.loads(added.content)["todo"]["id"]

    listed = json.loads(
        call(registry, ctx, "todo", {"action": "list"}).content
    )
    assert listed["count"] == 1

    completed = json.loads(
        call(
            registry,
            ctx,
            "todo",
            {"action": "complete", "todo_id": todo_id},
        ).content
    )
    assert completed["todo"]["done"] is True

    deleted = call(
        registry, ctx, "todo", {"action": "delete", "todo_id": todo_id}
    )
    assert deleted.ok

    # A different session must not see the first session's todos.
    other = make_context(tmp_path, make_session("s_other"))
    other_list = json.loads(
        call(registry, other, "todo", {"action": "list"}).content
    )
    assert other_list["count"] == 0


def test_todo_validation_errors(registry, tmp_path):
    ctx = make_context(tmp_path)
    missing_text = call(registry, ctx, "todo", {"action": "add"})
    assert not missing_text.ok
    assert missing_text.error_type == "todo_error"

    missing_id = call(registry, ctx, "todo", {"action": "complete"})
    assert not missing_id.ok
    assert missing_id.error_type == "todo_error"


def test_read_docs_list_and_read(registry, tmp_path):
    ctx = make_context(tmp_path)
    listed = json.loads(
        call(registry, ctx, "read_docs", {"action": "list"}).content
    )
    assert "guide.md" in listed["files"]
    assert "notes.txt" in listed["files"]
    assert "secret.bin" not in listed["files"]

    read = call(
        registry, ctx, "read_docs", {"action": "read", "path": "guide.md"}
    )
    assert read.ok
    assert "hello docs" in read.content
    assert "FILE: guide.md" in read.content


@pytest.mark.parametrize(
    "path",
    [
        "../secret.md",
        "..\\secret.md",
        "/etc/passwd",
        "C:\\Windows\\win.ini",
        "a/../../secret.md",
    ],
)
def test_read_docs_rejects_traversal(registry, tmp_path, path):
    result = call(
        registry, make_context(tmp_path), "read_docs",
        {"action": "read", "path": path},
    )
    assert not result.ok
    assert result.error_type == "read_docs_error"


def test_read_docs_rejects_binary_and_truncates_large(registry, tmp_path):
    ctx = make_context(tmp_path)
    binary = call(
        registry, ctx, "read_docs", {"action": "read", "path": "secret.bin"}
    )
    assert not binary.ok

    large = call(
        registry,
        ctx,
        "read_docs",
        {"action": "read", "path": "long.md", "max_chars": 500},
    )
    assert large.ok
    assert "[truncated]" in large.content
    assert len(large.content) < 1000


def test_registry_reports_validation_errors(registry, tmp_path):
    result = call(registry, make_context(tmp_path), "weather", {})
    assert not result.ok
    assert result.error_type == "validation_error"
    assert "city" in result.content


def test_todo_add_reuses_result_for_same_tool_call(registry, tmp_path):
    ctx = make_context(tmp_path)

    first = call(registry, ctx, "todo", {"action": "add", "text": "买牛奶"})
    replay = call(registry, ctx, "todo", {"action": "add", "text": "买牛奶"})

    assert first.ok
    assert replay.ok
    assert replay.meta.get("replayed") is True
    assert len(ctx.session.todos) == 1
    assert ctx.session.tool_results