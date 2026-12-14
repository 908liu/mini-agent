"""Per-session JSONL trace logger.

Trace is auxiliary: a disk error must never break the agent loop. Strings are
redacted and truncated so secrets or giant tool outputs do not end up in logs.
"""

from __future__ import annotations

import json
import threading
from collections import deque
from pathlib import Path
from typing import Any, Callable

from app.agent.llm import redact
from app.types import now_iso

_MAX_STRING = 1000


def _sanitize(value: Any) -> Any:
    if isinstance(value, str):
        text = redact(value)
        if len(text) > _MAX_STRING:
            return text[:_MAX_STRING] + "...[truncated]"
        return text
    if isinstance(value, dict):
        return {str(key): _sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(item) for item in value]
    return value


def format_event(event: dict[str, Any]) -> str:
    kind = event.get("kind")
    data = event.get("data") or {}
    if kind == "tool_call":
        args = json.dumps(data.get("args") or {}, ensure_ascii=False)
        return f"[tool] {data.get('name')} {args}"
    if kind == "tool_result":
        status = "ok" if data.get("ok") else data.get("error") or "error"
        preview = str(data.get("preview") or "").replace("\n", " ")[:300]
        return f"[result:{status}] {preview}"
    if kind == "compaction":
        return (
            f"[memory] compacted up to message {data.get('upto')} "
            f"({data.get('strategy')})"
        )
    if kind == "error":
        return f"[error] {data.get('stage')}: {data.get('error')}"
    if kind == "llm_request":
        return (
            f"[llm] model={data.get('model')} tokens~{data.get('tokens')} "
            f"protocol={data.get('protocol')}"
        )
    if kind == "parse":
        thought = str(data.get("thought") or "").strip().replace("\n", " ")
        return f"[thought] {thought[:500]}" if thought else ""
    return ""


class TraceLogger:
    def __init__(
        self,
        path: Path,
        session_id: str,
        echo: Callable[[str], None] | None = None,
        show_thought: bool = True,
    ) -> None:
        self.path = Path(path)
        self.session_id = session_id
        self.echo = echo
        self.show_thought = show_thought
        self._lock = threading.Lock()
        self._recent: deque[dict[str, Any]] = deque(maxlen=50)

    def emit(
        self,
        kind: str,
        *,
        turn_id: str = "",
        duration_ms: int | None = None,
        **data: Any,
    ) -> None:
        event: dict[str, Any] = {
            "ts": now_iso(),
            "session_id": self.session_id,
            "turn_id": turn_id,
            "kind": kind,
            "data": _sanitize(data),
        }
        if duration_ms is not None:
            event["duration_ms"] = int(duration_ms)

        with self._lock:
            self._recent.append(event)
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "a", encoding="utf-8", newline="\n") as handle:
                    handle.write(json.dumps(event, ensure_ascii=False) + "\n")
            except OSError:
                pass

        if self.echo:
            if kind == "parse" and not self.show_thought:
                return
            line = format_event(event)
            if line:
                self.echo(line)

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        return list(self._recent)[-limit:]

    @staticmethod
    def read_tail(path: Path, limit: int = 20) -> list[dict[str, Any]]:
        if not Path(path).is_file():
            return []
        try:
            lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return []
        events: list[dict[str, Any]] = []
        for line in lines[-limit:]:
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return events