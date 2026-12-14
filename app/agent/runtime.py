"""Application-facing orchestration for one agent run."""

import uuid
from typing import Any

from app.agent.agent_loop import AgentLoop
from app.config import Config
from app.session.manager import SessionManager
from app.tools.registry import ToolRegistry
from app.tracing.logger import TraceLogger
from app.types import Message, RunResult, Session


class AgentRuntime:
    """Application-facing wrapper around the agent loop."""

    def __init__(
        self,
        *,
        config: Config,
        llm: Any,
        registry: ToolRegistry,
        sessions: SessionManager,
        echo=None,
    ) -> None:
        self.config = config
        self.llm = llm
        self.registry = registry
        self.sessions = sessions
        self.echo = echo
        self._traces: dict[str, TraceLogger] = {}
        self.agent_loop = AgentLoop(
            config=config,
            llm=llm,
            registry=registry,
        )

    def _trace_for(self, session: Session) -> TraceLogger:
        trace = self._traces.get(session.id)
        if trace is None:
            trace = TraceLogger(
                self.sessions.trace_path(session.id),
                session.id,
                echo=self.echo,
                show_thought=self.config.show_thought,
            )
            self._traces[session.id] = trace
        return trace

    def _save(self, session: Session, trace: TraceLogger) -> None:
        try:
            self.sessions.save(session)
        except OSError as exc:
            trace.emit("error", stage="storage", error=str(exc))

    def run(self, session: Session, user_text: str) -> RunResult:
        text = (user_text or "").strip()
        if not text:
            return RunResult("请输入内容。", "error", error="empty user input")

        turn_id = uuid.uuid4().hex[:10]
        session.turn_count += 1
        session.messages.append(Message(role="user", content=text))

        trace = self._trace_for(session)
        trace.emit("user_input", turn_id=turn_id, text=text)
        try:
            return self.agent_loop.run(session, trace=trace, turn_id=turn_id)
        except Exception as exc:  # noqa: BLE001 - runtime is the error boundary
            message = f"Agent 运行失败：{exc}"
            trace.emit("error", turn_id=turn_id, stage="runtime", error=str(exc))
            return RunResult(message, "error", error=str(exc))
        finally:
            self._save(session, trace)
