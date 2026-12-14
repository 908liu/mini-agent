"""OpenAI-compatible chat-completions client.

Only the standard library plus httpx. The client is intentionally small:
build the payload, retry transient failures, normalize the response, and
redact secrets from error messages.
"""

from __future__ import annotations

import re
import time
from typing import Any, Callable

import httpx

from app.types import LLMResponse, LLMToolCall

_SECRET_RE = re.compile(r"sk-[A-Za-z0-9_\-]{8,}")


def redact(text: str) -> str:
    return _SECRET_RE.sub("sk-***", text)


class LLMError(RuntimeError):
    """Base class for LLM call failures."""


class LLMConfigError(LLMError):
    """Bad or missing credentials/configuration."""


class ToolsUnsupportedError(LLMError):
    """The provider rejected the `tools` parameter."""


class OpenAIChatClient:
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        timeout: float = 60.0,
        max_retries: int = 2,
        temperature: float = 0.2,
        sleep_fn: Callable[[float], None] = time.sleep,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_retries = max(0, max_retries)
        self.sleep_fn = sleep_fn
        self._client = httpx.Client(timeout=timeout, transport=transport)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "OpenAIChatClient":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    @property
    def endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return self.base_url + "/chat/completions"

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        last_error = "unknown error"
        for attempt in range(self.max_retries + 1):
            if attempt > 0:
                self.sleep_fn(float(2 ** (attempt - 1)))

            try:
                response = self._client.post(
                    self.endpoint, headers=headers, json=payload
                )
            except httpx.TimeoutException:
                last_error = "request timed out"
                if attempt < self.max_retries:
                    continue
                raise LLMError(
                    f"LLM request failed after {attempt + 1} attempts: {last_error}"
                ) from None
            except httpx.HTTPError as exc:
                last_error = f"network error: {type(exc).__name__}: {exc}"
                if attempt < self.max_retries:
                    continue
                raise LLMError(
                    f"LLM request failed after {attempt + 1} attempts: {redact(last_error)}"
                ) from None

            status = response.status_code
            if status == 200:
                try:
                    data = response.json()
                except ValueError:
                    raise LLMError("LLM returned a non-JSON response") from None
                return self._normalize(data)

            body = redact(response.text[:800])

            if status in {401, 403}:
                raise LLMConfigError(
                    "LLM authentication failed. Check OPENAI_API_KEY, "
                    "OPENAI_BASE_URL and MINI_AGENT_MODEL."
                )

            if status == 400 and tools:
                lowered = body.lower()
                if "tool" in lowered or "function" in lowered:
                    raise ToolsUnsupportedError(
                        "provider rejected the tools parameter; falling back to "
                        f"the text protocol. Response: {body}"
                    )

            if status == 429 or 500 <= status < 600:
                last_error = f"HTTP {status}: {body}"
                if attempt < self.max_retries:
                    continue
                raise LLMError(
                    f"LLM request failed after {attempt + 1} attempts: {last_error}"
                )

            raise LLMError(f"LLM request failed with HTTP {status}: {body}")

        raise LLMError(f"LLM request failed: {redact(last_error)}")

    @staticmethod
    def _normalize(data: dict[str, Any]) -> LLMResponse:
        try:
            choice = data["choices"][0]
        except (KeyError, IndexError, TypeError):
            raise LLMError("LLM response is missing choices[0]") from None

        message = choice.get("message") or {}
        content = message.get("content") or ""
        if isinstance(content, list):
            # Defensive: some compatible providers return content parts.
            content = "".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict)
            )

        tool_calls: list[LLMToolCall] = []
        for item in message.get("tool_calls") or []:
            if not isinstance(item, dict):
                continue
            function = item.get("function") or {}
            tool_calls.append(
                LLMToolCall(
                    id=str(item.get("id") or ""),
                    name=str(function.get("name") or ""),
                    arguments=function.get("arguments", "{}"),
                )
            )

        return LLMResponse(
            content=str(content),
            tool_calls=tool_calls,
            finish_reason=str(choice.get("finish_reason") or ""),
            usage=dict(data.get("usage") or {}),
            raw=data,
        )