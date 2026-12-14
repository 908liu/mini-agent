"""Scripted LLM and response builders for offline tests."""

from __future__ import annotations

import copy
import json
from typing import Any, Callable

from app.types import LLMResponse, LLMToolCall


def final(text: str, thought: str = "") -> LLMResponse:
    content = text if not thought else f"Thought: {thought}\nFinal Answer: {text}"
    return LLMResponse(content=content, finish_reason="stop")


def native(*calls: tuple[str, dict[str, Any]], content: str = "") -> LLMResponse:
    tool_calls = [
        LLMToolCall(
            id=f"call_{index}",
            name=name,
            arguments=json.dumps(args, ensure_ascii=False),
        )
        for index, (name, args) in enumerate(calls)
    ]
    return LLMResponse(
        content=content,
        tool_calls=tool_calls,
        finish_reason="tool_calls",
    )


def native_raw(
    name: str,
    arguments: str,
    *,
    call_id: str = "call_x",
    content: str = "",
) -> LLMResponse:
    return LLMResponse(
        content=content,
        tool_calls=[
            LLMToolCall(id=call_id, name=name, arguments=arguments)
        ],
        finish_reason="tool_calls",
    )


def fence_tool(
    name: str, args: dict[str, Any], thought: str = ""
) -> LLMResponse:
    payload = json.dumps(
        {"thought": thought, "tool": name, "args": args},
        ensure_ascii=False,
    )
    return LLMResponse(
        content=f"```json\n{payload}\n```", finish_reason="stop"
    )


def fence_final(text: str, thought: str = "") -> LLMResponse:
    payload = json.dumps(
        {"thought": thought, "final": text}, ensure_ascii=False
    )
    return LLMResponse(
        content=f"```json\n{payload}\n```", finish_reason="stop"
    )


def react_tool(
    name: str, args: dict[str, Any] | str, thought: str = ""
) -> LLMResponse:
    action_input = (
        args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
    )
    return LLMResponse(
        content=(
            f"Thought: {thought}\nAction: {name}\n"
            f"Action Input: {action_input}"
        ),
        finish_reason="stop",
    )


def react_final(text: str, thought: str = "") -> LLMResponse:
    return LLMResponse(
        content=f"Thought: {thought}\nFinal Answer: {text}",
        finish_reason="stop",
    )


def empty() -> LLMResponse:
    return LLMResponse(content="", finish_reason="stop")


def assert_valid_pairing(messages: list[dict[str, Any]]) -> None:
    """Fail fast if assistant tool_calls are not followed by their tool results."""
    pending: set[str] = set()
    for message in messages:
        role = message.get("role")
        if role == "assistant" and message.get("tool_calls"):
            if pending:
                raise AssertionError(
                    "assistant tool_calls were not followed by tool results"
                )
            pending = {call.get("id", "") for call in message["tool_calls"]}
        elif role == "tool":
            call_id = message.get("tool_call_id", "")
            if call_id not in pending:
                raise AssertionError(
                    f"orphan tool message for call id {call_id!r}"
                )
            pending.discard(call_id)
        elif pending:
            raise AssertionError(
                "assistant tool_calls were not followed by tool results"
            )
    if pending:
        raise AssertionError("messages end with unanswered tool_calls")


class ScriptedLLM:
    """Returns scripted responses while recording every request."""

    def __init__(self, script: list[Any], model: str = "fake-model") -> None:
        self.script = list(script)
        self.model = model
        self.requests: list[dict[str, Any]] = []

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        assert_valid_pairing(messages)
        self.requests.append(
            {
                "messages": copy.deepcopy(messages),
                "tools": copy.deepcopy(tools),
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        if not self.script:
            raise AssertionError("ScriptedLLM ran out of scripted responses")
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        if callable(item) and not isinstance(item, LLMResponse):
            return item(messages, tools)
        return item

    def assert_consumed(self) -> None:
        if self.script:
            raise AssertionError(
                f"{len(self.script)} scripted response(s) were not consumed"
            )