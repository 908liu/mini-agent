"""Tool registry: registration, schema export, validation and execution."""

from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from typing import Any, Callable

from app.tools.validation import ValidationError, validate_args
from app.types import ToolCall, ToolContext, ToolResult

ToolHandler = Callable[[dict[str, Any], ToolContext], str | dict[str, Any] | ToolResult]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler
    timeout_s: float = 10.0
    idempotent: bool = False
    side_effect: bool = False
    max_retries: int = 0
    retryable_error_types: tuple[str, ...] = ()


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if not spec.name or not spec.name.replace("_", "").isalnum():
            raise ValueError(f"invalid tool name: {spec.name!r}")
        if spec.name in self._tools:
            raise ValueError(f"tool {spec.name!r} is already registered")
        if not isinstance(spec.parameters, dict):
            raise ValueError(f"tool {spec.name!r} parameters must be a dict")
        if not callable(spec.handler):
            raise ValueError(f"tool {spec.name!r} handler must be callable")
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.parameters,
                },
            }
            for spec in self._tools.values()
        ]

    def execute(self, call: ToolCall, context: ToolContext) -> ToolResult:
        started = time.perf_counter()
        spec = self.get(call.name)
        if spec is None:
            return ToolResult(
                ok=False,
                content=(
                    f"ERROR unknown_tool: {call.name!r} is not registered. "
                    f"Available tools: {', '.join(self.names())}"
                ),
                error_type="unknown_tool",
                duration_ms=0,
            )

        if call.args_error:
            return ToolResult(
                ok=False,
                content=f"ERROR invalid_arguments: {call.args_error}",
                error_type="validation_error",
                duration_ms=0,
            )

        try:
            args, warnings = validate_args(spec.parameters, call.args)
        except ValidationError as exc:
            return ToolResult(
                ok=False,
                content=f"ERROR validation_error: {exc}",
                error_type="validation_error",
                duration_ms=0,
            )

        ledger_key = ""
        args_hash = ""
        if spec.idempotent and call.id:
            args_hash = hashlib.sha256(
                json.dumps(args, sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()
            ledger_key = f"{context.session.id}:{call.name}:{call.id}:{args_hash}"
            ledger = context.session.tool_results.get(ledger_key)
            if ledger:
                if ledger.get("args_hash") != args_hash:
                    return ToolResult(
                        ok=False,
                        content="ERROR idempotency_conflict: same tool_call.id used with different arguments",
                        error_type="idempotency_conflict",
                        duration_ms=0,
                    )
                if ledger.get("status") == "succeeded":
                    return ToolResult(
                        ok=bool(ledger.get("ok")),
                        content=str(ledger.get("content") or ""),
                        error_type=ledger.get("error_type"),
                        duration_ms=int(ledger.get("duration_ms") or 0),
                        meta={**dict(ledger.get("meta") or {}), "replayed": True},
                    )
                if ledger.get("status") == "in_progress":
                    return ToolResult(
                        ok=False,
                        content="ERROR idempotency_conflict: tool call is still in progress",
                        error_type="tool_in_progress",
                        duration_ms=0,
                    )

            context.session.tool_results[ledger_key] = {
                "status": "in_progress",
                "args_hash": args_hash,
                "name": spec.name,
            }

        try:
            raw = self._invoke_with_timeout(spec, args, context)
        except FutureTimeout:
            result = ToolResult(
                ok=False,
                content=(
                    f"ERROR timeout: tool {spec.name!r} exceeded "
                    f"{spec.timeout_s:g}s"
                ),
                error_type="timeout",
                duration_ms=int((time.perf_counter() - started) * 1000),
            )
            if ledger_key:
                context.session.tool_results[ledger_key] = {
                    "status": "failed",
                    "args_hash": args_hash,
                    "name": spec.name,
                    "ok": result.ok,
                    "content": result.content,
                    "error_type": result.error_type,
                    "duration_ms": result.duration_ms,
                    "meta": result.meta,
                }
            return result
        except Exception as exc:  # noqa: BLE001 - tools must never crash the loop
            result = ToolResult(
                ok=False,
                content=f"ERROR tool_exception: {type(exc).__name__}: {exc}",
                error_type="tool_exception",
                duration_ms=int((time.perf_counter() - started) * 1000),
            )
            if ledger_key:
                context.session.tool_results[ledger_key] = {
                    "status": "failed",
                    "args_hash": args_hash,
                    "name": spec.name,
                    "ok": result.ok,
                    "content": result.content,
                    "error_type": result.error_type,
                    "duration_ms": result.duration_ms,
                    "meta": result.meta,
                }
            return result

        if isinstance(raw, ToolResult):
            result = raw
        elif isinstance(raw, str):
            result = ToolResult(ok=True, content=raw)
        else:
            try:
                content = json.dumps(raw, ensure_ascii=False)
            except (TypeError, ValueError):
                content = str(raw)
            result = ToolResult(ok=True, content=content)

        if warnings:
            result.meta.setdefault("warnings", []).extend(warnings)
        result.duration_ms = int((time.perf_counter() - started) * 1000)
        if ledger_key:
            context.session.tool_results[ledger_key] = {
                "status": "succeeded" if result.ok else "failed",
                "args_hash": args_hash,
                "name": spec.name,
                "ok": result.ok,
                "content": result.content,
                "error_type": result.error_type,
                "duration_ms": result.duration_ms,
                "meta": result.meta,
            }
        return result

    @staticmethod
    def _invoke_with_timeout(
        spec: ToolSpec, args: dict[str, Any], context: ToolContext
    ) -> str | dict[str, Any] | ToolResult:
        # A fresh executor per call keeps timeouts isolated. On timeout the
        # worker thread cannot be force-killed in Python; built-in tools are
        # bounded local operations, so this is a protective guard only.
        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(spec.handler, args, context)
        try:
            return future.result(timeout=spec.timeout_s)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)