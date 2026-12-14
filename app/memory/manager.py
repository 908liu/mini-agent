"""Memory management: decide when to compact and how to store the summary."""

from __future__ import annotations

from typing import Any

from app.context.builder import ContextBuilder
from app.memory.summarizer import Summarizer
from app.tracing.logger import TraceLogger
from app.types import Session


class MemoryManager:
    def __init__(
        self,
        builder: ContextBuilder,
        summarizer: Summarizer,
        trace: TraceLogger,
    ) -> None:
        self.builder = builder
        self.summarizer = summarizer
        self.trace = trace

    def maybe_compact(
        self,
        session: Session,
        *,
        text_mode: bool,
        schemas: list[dict[str, Any]],
    ) -> bool:
        if not self.builder.should_compact(
            session, text_mode=text_mode, schemas=schemas
        ):
            return False

        cutoff = self.builder.safe_cutoff(session, keep_user_turns=2)
        if cutoff <= session.summary_upto:
            return False

        history = self.builder.format_for_summary(
            session, session.summary_upto, cutoff
        )
        old_summary = session.summary
        strategy = "llm"
        try:
            new_summary = self.summarizer.summarize(old_summary, history)
        except Exception as exc:  # noqa: BLE001 - compaction must never break a run
            new_summary = self.summarizer.deterministic(
                old_summary, session, session.summary_upto, cutoff
            )
            strategy = f"fallback:{type(exc).__name__}"

        session.summary = new_summary
        session.summary_upto = cutoff
        self.trace.emit(
            "compaction",
            strategy=strategy,
            upto=cutoff,
            summary_chars=len(new_summary),
        )
        return True