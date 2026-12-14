"""Parse model output into a normalized AssistantTurn.

Priority:
1. Native OpenAI tool_calls (most reliable).
2. JSON action blocks in text (```json fenced or a whole-JSON reply).
3. ReAct-style Thought/Action/Action Input/Final Answer.
4. Plain text as the final answer.

The parser never executes anything; it only extracts intent.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

from app.types import AssistantTurn, LLMResponse, ToolCall

_FENCE_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)
_THOUGHT_RE = re.compile(
    r"Thought:\s*(.*?)(?=\n\s*(?:Action:|Final Answer:)|$)", re.S | re.I
)
_ACTION_RE = re.compile(
    r"Action:\s*([A-Za-z_][\w]*)\s*\n+\s*Action Input:\s*(.*?)"
    r"(?=\n\s*(?:Thought:|Action:|Final Answer:)|\Z)",
    re.S | re.I,
)
_FINAL_RE = re.compile(r"Final Answer:\s*(.*)\Z", re.S | re.I)


def _new_call_id() -> str:
    return f"text_{uuid.uuid4().hex[:10]}"


def _parse_arguments(raw: str | dict[str, Any]) -> tuple[dict[str, Any], str, str | None]:
    if isinstance(raw, dict):
        return dict(raw), json.dumps(raw, ensure_ascii=False), None
    text = str(raw or "").strip()
    if not text:
        return {}, "", None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        return {}, text, f"arguments are not valid JSON: {exc.msg}"
    if not isinstance(parsed, dict):
        return {}, text, "arguments must be a JSON object"
    return parsed, text, None


def _stringify(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)) or value is None:
        return str(value)
    return json.dumps(value, ensure_ascii=False)


def _args_from_text(
    text: str, name: str, tools: dict[str, dict[str, Any]] | None
) -> tuple[dict[str, Any], str | None]:
    stripped = text.strip()
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict):
        return parsed, None
    if isinstance(parsed, (str, int, float, bool)):
        stripped = str(parsed)

    schema = (tools or {}).get(name) or {}
    properties = schema.get("properties") or {}
    required = schema.get("required") or []
    string_fields = [
        key
        for key in required
        if isinstance(properties.get(key), dict)
        and properties[key].get("type") == "string"
    ]
    if len(string_fields) == 1:
        return {string_fields[0]: stripped}, None
    return {}, f"arguments for tool {name!r} must be a JSON object"


def _make_call(
    name: str,
    raw_args: Any,
    tools: dict[str, dict[str, Any]] | None,
) -> ToolCall | None:
    name = str(name or "").strip()
    if not name:
        return None
    if isinstance(raw_args, str):
        args, args_error = _args_from_text(raw_args, name, tools)
        raw = raw_args
    elif isinstance(raw_args, dict):
        args, raw, args_error = dict(raw_args), json.dumps(raw_args, ensure_ascii=False), None
    elif raw_args is None:
        args, raw, args_error = {}, "", None
    else:
        args, raw = {}, json.dumps(raw_args, ensure_ascii=False)
        args_error = "arguments must be a JSON object"
    return ToolCall(id=_new_call_id(), name=name, args=args, raw_args=raw, args_error=args_error)


def _actions_from_object(
    payload: dict[str, Any], tools: dict[str, dict[str, Any]] | None
) -> tuple[str, list[ToolCall], str | None] | None:
    thought = _stringify(payload.get("thought") or payload.get("reasoning") or "").strip()

    if "final" in payload:
        return thought, [], _stringify(payload["final"])

    calls: list[ToolCall] = []
    raw_calls = payload.get("tool_calls") or payload.get("tools")
    if isinstance(raw_calls, list):
        for item in raw_calls:
            if not isinstance(item, dict):
                continue
            function = item.get("function") if isinstance(item.get("function"), dict) else {}
            name = item.get("tool") or item.get("action") or item.get("name") or function.get("name")
            args = item.get(
                "args",
                item.get("arguments", item.get("action_input", function.get("arguments", {}))),
            )
            call = _make_call(name, args, tools)
            if call:
                calls.append(call)
        if calls:
            return thought, calls, None

    name = payload.get("tool") or payload.get("action") or payload.get("name")
    if name and ("args" in payload or "arguments" in payload or "action_input" in payload):
        args = payload.get("args", payload.get("arguments", payload.get("action_input", {})))
        call = _make_call(name, args, tools)
        if call:
            return thought, [call], None
    return None


def _parse_text_payloads(
    content: str, tools: dict[str, dict[str, Any]] | None
) -> tuple[str, list[ToolCall], str | None] | None:
    payloads: list[dict[str, Any]] = []
    for match in _FENCE_BLOCK_RE.finditer(content):
        block = match.group(1).strip()
        if not block:
            continue
        try:
            parsed = json.loads(block)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            payloads.append(parsed)

    stripped = content.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            pass
        else:
            if isinstance(parsed, dict):
                payloads.append(parsed)

    thoughts: list[str] = []
    calls: list[ToolCall] = []
    final: str | None = None
    for payload in payloads:
        result = _actions_from_object(payload, tools)
        if result is None:
            continue
        thought, payload_calls, payload_final = result
        if thought:
            thoughts.append(thought)
        if payload_final is not None:
            final = payload_final
        calls.extend(payload_calls)

    if final is not None:
        return "\n".join(thoughts).strip(), [], final
    if calls:
        return "\n".join(thoughts).strip(), calls, None
    return None


def _looks_like_action(content: str) -> bool:
    stripped = content.strip()
    lowered = stripped.lower()
    if stripped.startswith("{") and ('"tool"' in lowered or '"final"' in lowered):
        return True
    if "```" in stripped and ('"tool"' in lowered or '"final"' in lowered):
        return True
    return False


def parse(
    response: LLMResponse,
    *,
    native_enabled: bool = True,
    tools: dict[str, dict[str, Any]] | None = None,
) -> AssistantTurn:
    """Normalize an LLM response into thought / tool_calls / final_text."""
    content = (response.content or "").strip()

    if native_enabled and response.tool_calls:
        calls: list[ToolCall] = []
        seen: set[str] = set()
        for index, raw_call in enumerate(response.tool_calls):
            call_id = raw_call.id or f"call_{uuid.uuid4().hex[:10]}"
            while call_id in seen:
                call_id = f"{call_id}_{index}"
            seen.add(call_id)
            args, raw_args, args_error = _parse_arguments(raw_call.arguments)
            calls.append(
                ToolCall(
                    id=call_id,
                    name=raw_call.name,
                    args=args,
                    raw_args=raw_args,
                    args_error=args_error,
                )
            )
        return AssistantTurn(
            thought=content,
            tool_calls=calls,
            final_text=None,
            parse_mode="native",
            raw_text=content,
        )

    if not content:
        return AssistantTurn(
            thought="",
            tool_calls=[],
            final_text=None,
            parse_mode="empty",
            parse_error="empty response",
            raw_text=content,
        )

    payload_result = _parse_text_payloads(content, tools)
    if payload_result is not None:
        thought, calls, final = payload_result
        if calls:
            return AssistantTurn(
                thought=thought,
                tool_calls=calls,
                final_text=None,
                parse_mode="json",
                raw_text=content,
            )
        return AssistantTurn(
            thought=thought,
            tool_calls=[],
            final_text=final,
            parse_mode="json",
            raw_text=content,
        )

    final_match = _FINAL_RE.search(content)
    if final_match:
        thoughts = [match.group(1).strip() for match in _THOUGHT_RE.finditer(content)]
        return AssistantTurn(
            thought="\n".join(thoughts).strip(),
            tool_calls=[],
            final_text=final_match.group(1).strip(),
            parse_mode="react",
            raw_text=content,
        )

    react_calls: list[ToolCall] = []
    for match in _ACTION_RE.finditer(content):
        name = match.group(1).strip()
        raw_input = match.group(2).strip()
        call = _make_call(name, raw_input, tools)
        if call:
            react_calls.append(call)
    if react_calls:
        thoughts = [match.group(1).strip() for match in _THOUGHT_RE.finditer(content)]
        return AssistantTurn(
            thought="\n".join(thoughts).strip(),
            tool_calls=react_calls,
            final_text=None,
            parse_mode="react",
            raw_text=content,
        )

    if _looks_like_action(content):
        return AssistantTurn(
            thought=content,
            tool_calls=[],
            final_text=None,
            parse_mode="json",
            parse_error="could not parse a valid action block",
            raw_text=content,
        )

    return AssistantTurn(
        thought="",
        tool_calls=[],
        final_text=content,
        parse_mode="plain",
        raw_text=content,
    )