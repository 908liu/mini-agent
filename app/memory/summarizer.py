"""LLM-based conversation compaction with a deterministic fallback."""

from __future__ import annotations

from app.agent.llm import LLMError
from app.agent.prompts import COMPACTION_SYSTEM_PROMPT, COMPACTION_USER_TEMPLATE
from app.types import Session


class Summarizer:
    def __init__(self, llm) -> None:
        self.llm = llm

    def summarize(self, old_summary: str, history: str) -> str:
        messages = [
            {"role": "system", "content": COMPACTION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": COMPACTION_USER_TEMPLATE.format(
                    summary=old_summary.strip() or "（无）",
                    history=history.strip() or "（无）",
                ),
            },
        ]
        response = self.llm.complete(
            messages,
            tools=None,
            temperature=0.0,
            max_tokens=600,
        )
        text = (response.content or "").strip()
        if not text:
            raise LLMError("compaction returned empty content")
        return text

    @staticmethod
    def deterministic(
        old_summary: str,
        session: Session,
        start: int,
        end: int,
    ) -> str:
        parts: list[str] = []
        if old_summary.strip():
            parts.append(old_summary.strip())

        for message in session.messages[start:end]:
            content = (message.content or "").strip()
            if message.role == "user" and message.meta.get(
                "kind"
            ) != "tool_observation":
                if content:
                    parts.append("用户：" + content[:120])
            elif (
                message.role == "assistant"
                and not message.tool_calls
                and content
            ):
                parts.append("助手：" + content[:120])

        text = "\n".join(part for part in parts if part)
        if len(text) > 1600:
            text = text[:1600] + "\n…"
        return text or "（更早内容已省略）"