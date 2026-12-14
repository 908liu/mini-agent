"""Agent loop: build context, call the model, execute tools, and stop."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from app.agent.llm import LLMError, ToolsUnsupportedError
from app.agent.parser import parse
from app.agent.prompts import (
    EMPTY_RESPONSE_MESSAGE,
    PARSE_RETRY_NUDGE,
    max_iterations_message,
)
from app.config import Config
from app.context.builder import ContextBuilder
from app.memory.manager import MemoryManager
from app.memory.summarizer import Summarizer
from app.tools.registry import ToolRegistry
from app.tracing.logger import TraceLogger
from app.types import (
    AssistantTurn,
    Message,
    RunResult,
    Session,
    ToolContext,
)

_MAX_TOOL_RESULT_CHARS = 4000


class AgentLoop:
    def __init__(
        self,
        *,
        config: Config,
        llm: Any,
        registry: ToolRegistry,
    ) -> None:
        self.config = config
        self.llm = llm
        self.registry = registry
        self.docs_root = Path(config.docs_dir)
        self._tools_unsupported = False
        self._builder = ContextBuilder(
            max_context_tokens=config.context_tokens,
            recent_messages=config.recent_messages,
        )

    def _text_mode(self) -> bool:
        return self.config.protocol == "text" or self._tools_unsupported

    @staticmethod
    def _needs_parse_retry(turn: AssistantTurn) -> bool:
        return turn.parse_error is not None or turn.parse_mode == "empty"

    @staticmethod
    def _final_text(turn: AssistantTurn) -> str:
        if turn.final_text is not None:
            return turn.final_text
        if turn.parse_error or turn.parse_mode == "empty":
            return EMPTY_RESPONSE_MESSAGE
        if turn.thought.strip():
            return turn.thought.strip()
        return EMPTY_RESPONSE_MESSAGE

    @staticmethod
    def _emit_response(trace: TraceLogger, turn_id: str, response: Any) -> None:
        trace.emit(
            "llm_response",
            turn_id=turn_id,
            finish=response.finish_reason,
            tool_calls=len(response.tool_calls),
            usage=response.usage,
        )

    @staticmethod
    def _emit_parse(trace: TraceLogger, turn_id: str, turn: AssistantTurn) -> None:
        trace.emit(
            "parse",
            turn_id=turn_id,
            mode=turn.parse_mode,
            error=turn.parse_error,
            thought=turn.thought,
        )

    @staticmethod
    def _emit_run_end(
        trace: TraceLogger,
        turn_id: str,
        status: str,
        llm_calls: int,
        tool_calls: int,
        started: float,
    ) -> None:
        trace.emit(
            "run_end",
            turn_id=turn_id,
            status=status,
            llm_calls=llm_calls,
            tool_calls=tool_calls,
            duration_ms=int((time.perf_counter() - started) * 1000),
        )

    def _execute_tool_turn(
        self,
        session: Session,
        turn: AssistantTurn,
        trace: TraceLogger,
        turn_id: str,
    ) -> int:
        """Append the assistant action + one observation per tool call."""
        native_style = turn.parse_mode == "native"

        if native_style:
            session.messages.append(
                Message(
                    role="assistant",
                    content="",
                    tool_calls=turn.tool_calls,
                    meta={"thought": turn.thought},
                )
            )
        else:
            raw = turn.raw_text or self._synthesize_text_action(turn)
            session.messages.append(
                Message(
                    role="assistant",
                    content=raw,
                    meta={"thought": turn.thought, "kind": "text_action"},
                )
            )

        context = ToolContext(session=session, docs_root=self.docs_root)
        for call in turn.tool_calls:
            trace.emit(
                "tool_call",
                turn_id=turn_id,
                call_id=call.id,
                name=call.name,
                args=call.args,
            )
            result = self.registry.execute(call, context)
            content = result.content or ""
            if len(content) > _MAX_TOOL_RESULT_CHARS:
                content = content[:_MAX_TOOL_RESULT_CHARS] + "\n...[truncated]..."

            trace.emit(
                "tool_result",
                turn_id=turn_id,
                call_id=call.id,
                name=call.name,
                ok=result.ok,
                error=result.error_type,
                duration_ms=result.duration_ms,
                preview=content[:300],
            )

            if native_style:
                session.messages.append(
                    Message(
                        role="tool",
                        content=content,
                        tool_call_id=call.id,
                        name=call.name,
                        meta={
                            "ok": result.ok,
                            "error_type": result.error_type,
                        },
                    )
                )
            else:
                session.messages.append(
                    Message(
                        role="user",
                        content=f"[Tool Result: {call.name}]\n{content}",
                        meta={
                            "kind": "tool_observation",
                            "ok": result.ok,
                            "error_type": result.error_type,
                        },
                    )
                )

        return len(turn.tool_calls)

    @staticmethod
    def _synthesize_text_action(turn: AssistantTurn) -> str:
        calls = [
            {"tool": call.name, "args": call.args}
            for call in turn.tool_calls
        ]
        return json.dumps(
            {"thought": turn.thought, "tool_calls": calls},
            ensure_ascii=False,
        )

    def run(
        self, session: Session, *, trace: TraceLogger, turn_id: str
    ) -> RunResult:
        schemas = self.registry.schemas()
        tool_schema_map = {
            schema["function"]["name"]: schema["function"]["parameters"]
            for schema in schemas
        }
        memory = MemoryManager(self._builder, Summarizer(self.llm), trace)

        llm_calls = 0
        tool_calls = 0
        parse_retried = False
        started = time.perf_counter()

        try:
            while llm_calls < self.config.max_iterations:
                text_mode = self._text_mode()

                memory.maybe_compact(
                    session, text_mode=text_mode, schemas=schemas
                )

                built = self._builder.build(
                    session, text_mode=text_mode, schemas=schemas
                )
                llm_calls += 1
                trace.emit(
                    "llm_request",
                    turn_id=turn_id,
                    model=getattr(self.llm, "model", "unknown"),
                    tokens=built.estimated_tokens,
                    protocol="text" if text_mode else "native",
                    tools=len(schemas),
                    window=(built.window_start, built.window_end),
                )

                try:
                    response = self.llm.complete(
                        built.messages,
                        tools=None if text_mode else schemas,
                    )
                except ToolsUnsupportedError:
                    if self.config.protocol != "auto":
                        raise
                    self._tools_unsupported = True
                    text_mode = True
                    built = self._builder.build(
                        session, text_mode=True, schemas=schemas
                    )
                    trace.emit(
                        "protocol_fallback",
                        turn_id=turn_id,
                        reason="tools_unsupported",
                    )
                    response = self.llm.complete(built.messages, tools=None)

                self._emit_response(trace, turn_id, response)
                turn = parse(
                    response,
                    native_enabled=not text_mode,
                    tools=tool_schema_map,
                )
                self._emit_parse(trace, turn_id, turn)

                if (
                    self._needs_parse_retry(turn)
                    and not parse_retried
                    and llm_calls < self.config.max_iterations
                ):
                    parse_retried = True
                    llm_calls += 1
                    retry_messages = built.messages + [
                        {"role": "user", "content": PARSE_RETRY_NUDGE}
                    ]
                    trace.emit(
                        "llm_request",
                        turn_id=turn_id,
                        model=getattr(self.llm, "model", "unknown"),
                        tokens=built.estimated_tokens,
                        protocol="text" if text_mode else "native",
                        tools=len(schemas),
                        retry=True,
                    )
                    response = self.llm.complete(
                        retry_messages,
                        tools=None if text_mode else schemas,
                    )
                    self._emit_response(trace, turn_id, response)
                    turn = parse(
                        response,
                        native_enabled=not text_mode,
                        tools=tool_schema_map,
                    )
                    self._emit_parse(trace, turn_id, turn)

                if turn.tool_calls:
                    tool_calls += self._execute_tool_turn(
                        session, turn, trace, turn_id
                    )

                    if llm_calls >= self.config.max_iterations:
                        final = max_iterations_message(
                            self.config.max_iterations
                        )
                        session.messages.append(
                            Message(role="assistant", content=final)
                        )
                        trace.emit(
                            "max_iterations",
                            turn_id=turn_id,
                            limit=self.config.max_iterations,
                            llm_calls=llm_calls,
                            tool_calls=tool_calls,
                        )
                        self._emit_run_end(
                            trace,
                            turn_id,
                            "max_iterations",
                            llm_calls,
                            tool_calls,
                            started,
                        )
                        return RunResult(
                            final,
                            "max_iterations",
                            llm_calls,
                            tool_calls,
                        )
                    continue

                final = self._final_text(turn)
                session.messages.append(
                    Message(role="assistant", content=final)
                )
                trace.emit("final", turn_id=turn_id, text=final)
                self._emit_run_end(
                    trace, turn_id, "final", llm_calls, tool_calls, started
                )
                return RunResult(final, "final", llm_calls, tool_calls)

            final = max_iterations_message(self.config.max_iterations)
            session.messages.append(Message(role="assistant", content=final))
            trace.emit(
                "max_iterations",
                turn_id=turn_id,
                limit=self.config.max_iterations,
                llm_calls=llm_calls,
                tool_calls=tool_calls,
            )
            self._emit_run_end(
                trace,
                turn_id,
                "max_iterations",
                llm_calls,
                tool_calls,
                started,
            )
            return RunResult(final, "max_iterations", llm_calls, tool_calls)

        except LLMError as exc:
            message = f"模型调用失败：{exc}"
            trace.emit(
                "error", turn_id=turn_id, stage="llm", error=str(exc)
            )
            self._emit_run_end(
                trace, turn_id, "error", llm_calls, tool_calls, started
            )
            return RunResult(
                message,
                "error",
                llm_calls,
                tool_calls,
                str(exc),
            )
