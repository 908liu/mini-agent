"""Build the message list for one LLM call.

Placement order:
    [system] persona + rules + protocol
    [system] pending-todo snapshot
    [system] earlier-conversation summary
    [window] recent verbatim messages (user/assistant/tool groups)
    (the current user message is already the last item in the window)

The window is cut only at user-turn boundaries, so an assistant tool_call
message is never separated from its tool result.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from app.agent.prompts import build_system_prompt
from app.types import Message, Session

_NORMAL_TOOL_CHARS = 2000
_TIGHT_TOOL_CHARS = 800


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    cjk = sum(1 for char in text if "一" <= char <= "鿿")
    other = len(text) - cjk
    return int((cjk + other / 4) * 1.15) + 1


def _messages_tokens(messages: list[dict[str, Any]]) -> int:
    total = 0
    for message in messages:
        total += estimate_tokens(str(message.get("content") or "")) + 4
        if message.get("tool_calls"):
            total += estimate_tokens(
                json.dumps(message["tool_calls"], ensure_ascii=False)
            )
    return total


@dataclass
class BuiltContext:
    messages: list[dict[str, Any]]
    estimated_tokens: int
    window_start: int
    window_end: int
    text_mode: bool


class ContextBuilder:
    def __init__(
        self,
        *,
        max_context_tokens: int = 6000,
        recent_messages: int = 12,
    ) -> None:
        self.max_context_tokens = max_context_tokens
        self.recent_messages = recent_messages

    # ---------------------------------------------------------- system
    def _system_messages(
        self,
        session: Session,
        *,
        text_mode: bool,
        schemas: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": build_system_prompt(
                    session_title=session.title,
                    current_time=datetime.now().strftime("%Y-%m-%d %H:%M"),
                    text_mode=text_mode,
                    schemas=schemas,
                ),
            }
        ]

        todo_snapshot = self._todo_snapshot(session)
        if todo_snapshot:
            messages.append({"role": "system", "content": todo_snapshot})

        if session.summary:
            messages.append(
                {
                    "role": "system",
                    "content": "【更早对话摘要】\n" + session.summary,
                }
            )
        return messages

    @staticmethod
    def _todo_snapshot(session: Session) -> str:
        pending = session.pending_todos(10)
        if not pending:
            return ""
        total_pending = sum(1 for todo in session.todos if not todo.get("done"))
        lines = [f"- #{todo['id']} {todo['text']}" for todo in pending]
        suffix = (
            f"\n（共 {total_pending} 项未完成，仅显示前 10 项）"
            if total_pending > 10
            else ""
        )
        return "【当前未完成待办】\n" + "\n".join(lines) + suffix

    # ---------------------------------------------------------- window
    def _user_indices(self, session: Session) -> list[int]:
        return [
            index
            for index, message in enumerate(session.messages)
            if message.role == "user" and index >= session.summary_upto
        ]

    def select_window(
        self,
        session: Session,
        *,
        user_turns: int = 3,
        force_turns: bool = False,
    ) -> tuple[int, int]:
        end = len(session.messages)
        user_indices = self._user_indices(session)
        if not user_indices:
            return min(session.summary_upto, end), end

        desired = min(user_turns, len(user_indices))
        start = user_indices[-desired] if desired else user_indices[-1]

        # Prefer the last 2-3 turns, but cap the raw message count when the
        # most recent three turns are very long and at least two remain.
        if (
            not force_turns
            and end - start > self.recent_messages
            and len(user_indices) >= 2
        ):
            start = user_indices[-2]

        return max(start, session.summary_upto), end

    def _assemble(
        self,
        session: Session,
        *,
        text_mode: bool,
        schemas: list[dict[str, Any]],
        user_turns: int,
        tool_chars: int,
        force_turns: bool = False,
    ) -> tuple[list[dict[str, Any]], int, int]:
        messages = self._system_messages(
            session, text_mode=text_mode, schemas=schemas
        )
        start, end = self.select_window(
            session, user_turns=user_turns, force_turns=force_turns
        )

        for index in range(start, end):
            message = session.messages[index]
            wire = message.to_wire()
            is_tool_output = message.role == "tool" or message.meta.get(
                "kind"
            ) == "tool_observation"
            if is_tool_output:
                content = str(wire.get("content") or "")
                if len(content) > tool_chars:
                    wire["content"] = content[:tool_chars] + "\n...[truncated]..."
            messages.append(wire)

        return messages, start, end

    def _estimate(
        self, messages: list[dict[str, Any]], schemas: list[dict[str, Any]]
    ) -> int:
        schema_tokens = estimate_tokens(
            json.dumps(schemas, ensure_ascii=False)
        )
        return _messages_tokens(messages) + schema_tokens

    # ---------------------------------------------------------- public
    def build(
        self,
        session: Session,
        *,
        text_mode: bool,
        schemas: list[dict[str, Any]],
    ) -> BuiltContext:
        messages, start, end = self._assemble(
            session,
            text_mode=text_mode,
            schemas=schemas,
            user_turns=3,
            tool_chars=_NORMAL_TOOL_CHARS,
        )
        estimated = self._estimate(messages, schemas)

        if estimated > self.max_context_tokens:
            messages, start, end = self._assemble(
                session,
                text_mode=text_mode,
                schemas=schemas,
                user_turns=2,
                tool_chars=_TIGHT_TOOL_CHARS,
                force_turns=True,
            )
            estimated = self._estimate(messages, schemas)

        return BuiltContext(
            messages=messages,
            estimated_tokens=estimated,
            window_start=start,
            window_end=end,
            text_mode=text_mode,
        )

    def should_compact(
        self,
        session: Session,
        *,
        text_mode: bool,
        schemas: list[dict[str, Any]],
    ) -> bool:
        messages, _start, _end = self._assemble(
            session,
            text_mode=text_mode,
            schemas=schemas,
            user_turns=3,
            tool_chars=_NORMAL_TOOL_CHARS,
        )
        estimated = self._estimate(messages, schemas)
        pending_messages = len(session.messages) - session.summary_upto
        return (
            estimated > int(self.max_context_tokens * 0.8)
            or pending_messages > 40
        )

    def safe_cutoff(self, session: Session, keep_user_turns: int = 2) -> int:
        """Return a user-turn boundary; never split a tool call group."""
        user_indices = self._user_indices(session)
        if len(user_indices) <= keep_user_turns:
            return session.summary_upto
        cutoff = user_indices[-keep_user_turns]
        return max(cutoff, session.summary_upto)

    @staticmethod
    def format_for_summary(session: Session, start: int, end: int) -> str:
        lines: list[str] = []
        for message in session.messages[start:end]:
            content = (message.content or "").strip()
            if message.role == "tool":
                lines.append(
                    f"[tool:{message.name or '?'}] "
                    f"{content.replace(chr(10), ' ')[:800]}"
                )
            elif message.role == "assistant":
                if message.tool_calls:
                    names = ", ".join(call.name for call in message.tool_calls)
                    lines.append(f"[assistant->tools] {names}")
                elif content:
                    lines.append(f"[assistant] {content[:1000]}")
            elif message.role == "user":
                label = (
                    "[tool-result]"
                    if message.meta.get("kind") == "tool_observation"
                    else "[user]"
                )
                lines.append(f"{label} {content[:1000]}")
        return "\n".join(lines)