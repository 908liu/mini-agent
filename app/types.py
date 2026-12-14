"""Shared data structures for the mini-agent runtime.

All modules (runtime, tools, session, storage, context) depend on this module,
so it must not import any of them. That keeps the dependency graph acyclic.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

Role = Literal["system", "user", "assistant", "tool"]


def now_iso() -> str:
    """Local timezone ISO timestamp, second precision."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict[str, Any] = field(default_factory=dict)
    raw_args: str = ""
    args_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "args": self.args,
            "raw_args": self.raw_args,
            "args_error": self.args_error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ToolCall":
        return cls(
            id=str(data.get("id", "")),
            name=str(data.get("name", "")),
            args=dict(data.get("args") or {}),
            raw_args=str(data.get("raw_args", "")),
            args_error=data.get("args_error"),
        )


@dataclass
class Message:
    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_wire(self) -> dict[str, Any]:
        """Convert to the OpenAI chat-completions message shape.

        `meta` is intentionally never sent: it only carries display/debug data
        such as the agent's extracted thought.
        """
        payload: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.role == "assistant" and self.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": call.raw_args
                        or json.dumps(call.args, ensure_ascii=False),
                    },
                }
                for call in self.tool_calls
            ]
        if self.role == "tool":
            payload["tool_call_id"] = self.tool_call_id or ""
        return payload

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "content": self.content,
            "tool_calls": [call.to_dict() for call in self.tool_calls],
            "tool_call_id": self.tool_call_id,
            "name": self.name,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Message":
        role = data.get("role", "user")
        if role not in {"system", "user", "assistant", "tool"}:
            role = "user"
        return cls(
            role=role,
            content=str(data.get("content") or ""),
            tool_calls=[
                ToolCall.from_dict(item)
                for item in (data.get("tool_calls") or [])
                if isinstance(item, dict)
            ],
            tool_call_id=data.get("tool_call_id"),
            name=data.get("name"),
            meta=dict(data.get("meta") or {}),
        )


@dataclass
class AssistantTurn:
    """Normalized model output: thought, tool calls, or final answer."""

    thought: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    final_text: str | None = None
    parse_mode: Literal["native", "json", "react", "plain", "empty"] = "plain"
    parse_error: str | None = None
    raw_text: str = ""


@dataclass
class ToolResult:
    ok: bool
    content: str
    error_type: str | None = None
    duration_ms: int = 0
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMToolCall:
    id: str
    name: str
    arguments: str | dict[str, Any] = "{}"


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[LLMToolCall] = field(default_factory=list)
    finish_reason: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolContext:
    """Everything a tool handler is allowed to touch."""

    session: "Session"
    docs_root: Path


@dataclass
class Session:
    """One independent conversation window."""

    id: str
    title: str
    created_at: str
    updated_at: str
    messages: list[Message] = field(default_factory=list)
    summary: str = ""
    summary_upto: int = 0
    turn_count: int = 0
    todos: list[dict[str, Any]] = field(default_factory=list)
    todo_next_id: int = 1
    tool_results: dict[str, dict[str, Any]] = field(default_factory=dict)
    version: int = 1

    def pending_todos(self, limit: int = 10) -> list[dict[str, Any]]:
        pending = [todo for todo in self.todos if not todo.get("done")]
        return pending[:limit]

    def repair_pairing(self) -> None:
        """Make the persisted history valid for native tool calling.

        - Every assistant message with tool_calls gets exactly one tool result
          per call (missing ones are replaced with an interruption error).
        - Orphan tool messages are dropped.
        - Tool results are moved directly after their assistant message.
        """
        repaired: list[Message] = []
        index = 0
        total = len(self.messages)

        while index < total:
            message = self.messages[index]
            if message.role == "assistant" and message.tool_calls:
                repaired.append(message)
                wanted = {call.id for call in message.tool_calls}
                found: dict[str, Message] = {}
                cursor = index + 1
                while cursor < total and self.messages[cursor].role == "tool":
                    tool_message = self.messages[cursor]
                    call_id = tool_message.tool_call_id
                    if call_id in wanted and call_id not in found:
                        found[call_id] = tool_message
                    cursor += 1
                for call in message.tool_calls:
                    repaired.append(
                        found.get(call.id)
                        or Message(
                            role="tool",
                            content="ERROR interrupted: missing tool result",
                            tool_call_id=call.id,
                            name=call.name,
                        )
                    )
                index = cursor
            elif message.role == "tool":
                # Orphan: no preceding assistant tool_calls owns it.
                index += 1
            else:
                repaired.append(message)
                index += 1

        self.messages = repaired
        self.summary_upto = max(0, min(self.summary_upto, len(self.messages)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "id": self.id,
            "title": self.title,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "messages": [message.to_dict() for message in self.messages],
            "summary": self.summary,
            "summary_upto": self.summary_upto,
            "turn_count": self.turn_count,
            "todos": self.todos,
            "todo_next_id": self.todo_next_id,
            "tool_results": self.tool_results,
        }

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        fallback_id: str = "",
        fallback_title: str = "未命名",
    ) -> "Session":
        messages = [
            Message.from_dict(item)
            for item in (data.get("messages") or [])
            if isinstance(item, dict)
        ]
        session = cls(
            id=str(data.get("id") or fallback_id),
            title=str(data.get("title") or fallback_title),
            created_at=str(data.get("created_at") or now_iso()),
            updated_at=str(data.get("updated_at") or now_iso()),
            messages=messages,
            summary=str(data.get("summary") or ""),
            summary_upto=int(data.get("summary_upto") or 0),
            turn_count=int(data.get("turn_count") or 0),
            todos=[dict(item) for item in (data.get("todos") or []) if isinstance(item, dict)],
            todo_next_id=int(data.get("todo_next_id") or 1),
            tool_results={
                str(key): dict(value)
                for key, value in (data.get("tool_results") or {}).items()
                if isinstance(value, dict)
            },
            version=int(data.get("version") or 1),
        )
        session.summary_upto = max(0, min(session.summary_upto, len(session.messages)))
        return session


@dataclass
class RunResult:
    final_text: str
    stopped_reason: Literal["final", "max_iterations", "error"]
    llm_calls: int = 0
    tool_calls: int = 0
    error: str | None = None
