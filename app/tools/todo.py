"""Session-scoped todo tool.

Todos live on the Session object, so two windows cannot leak into each other
even by accident: the data is structurally separated per session.
"""

from __future__ import annotations

import json
from typing import Any

from app.tools.registry import ToolSpec
from app.types import Session, ToolContext, ToolResult, now_iso

_MAX_TODOS = 200
_MAX_TEXT_LENGTH = 200


def _snapshot(session: Session) -> dict[str, Any]:
    return {
        "todos": session.todos,
        "count": len(session.todos),
        "pending_count": sum(1 for todo in session.todos if not todo.get("done")),
    }


def manage_todo(args: dict[str, Any], context: ToolContext) -> ToolResult:
    session = context.session
    action = str(args["action"])

    if action == "add":
        text = str(args.get("text", "")).strip()
        if not text:
            return ToolResult(
                False,
                "ERROR todo_error: 'text' is required when action is add",
                "todo_error",
            )
        if len(text) > _MAX_TEXT_LENGTH:
            return ToolResult(
                False,
                f"ERROR todo_error: text exceeds {_MAX_TEXT_LENGTH} characters",
                "todo_error",
            )
        if len(session.todos) >= _MAX_TODOS:
            return ToolResult(
                False,
                f"ERROR todo_error: todo list is full ({_MAX_TODOS} items)",
                "todo_error",
            )
        todo = {
            "id": session.todo_next_id,
            "text": text,
            "done": False,
            "created_at": now_iso(),
            "completed_at": None,
        }
        session.todo_next_id += 1
        session.todos.append(todo)
        payload = {"action": "add", "todo": todo, **_snapshot(session)}
        return ToolResult(True, json.dumps(payload, ensure_ascii=False))

    if action == "list":
        payload = {"action": "list", **_snapshot(session)}
        return ToolResult(True, json.dumps(payload, ensure_ascii=False))

    todo_id = args.get("todo_id")
    if todo_id is None:
        return ToolResult(
            False,
            f"ERROR todo_error: 'todo_id' is required when action is {action}",
            "todo_error",
        )

    found = next(
        (todo for todo in session.todos if todo.get("id") == todo_id),
        None,
    )
    if found is None:
        available = [todo.get("id") for todo in session.todos]
        return ToolResult(
            False,
            f"ERROR todo_error: todo {todo_id} not found; available ids: {available}",
            "todo_error",
        )

    if action == "complete":
        found["done"] = True
        found["completed_at"] = now_iso()
        payload = {"action": "complete", "todo": found, **_snapshot(session)}
        return ToolResult(True, json.dumps(payload, ensure_ascii=False))

    if action == "delete":
        session.todos.remove(found)
        payload = {"action": "delete", "deleted": found, **_snapshot(session)}
        return ToolResult(True, json.dumps(payload, ensure_ascii=False))

    return ToolResult(
        False,
        f"ERROR todo_error: unknown action {action!r}",
        "todo_error",
    )


SPEC = ToolSpec(
    name="todo",
    description=(
        "Manage the current session's todo list. Todos are isolated per session. "
        "Actions: add (needs text), list, complete (needs todo_id), delete (needs todo_id)."
    ),
    parameters={
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "description": "Todo operation.",
                "enum": ["add", "list", "complete", "delete"],
            },
            "text": {
                "type": "string",
                "description": "Todo content, required for add.",
                "maxLength": _MAX_TEXT_LENGTH,
            },
            "todo_id": {
                "type": "integer",
                "description": "Todo id, required for complete/delete.",
                "minimum": 1,
            },
        },
        "required": ["action"],
        "additionalProperties": False,
    },
    handler=manage_todo,
    side_effect=True,
    idempotent=True,
)