"""Configuration loaded from environment variables and an optional .env file.

No API key is ever hard-coded. The key is only read from OPENAI_API_KEY and is
excluded from repr() so it cannot leak through logs or tracebacks.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_MODEL = "deepseek-chat"
VALID_PROTOCOLS = {"auto", "native", "text"}
PLACEHOLDER_KEY = "your-api-key-here"


class ConfigError(RuntimeError):
    """Raised when configuration is missing or invalid."""


def load_dotenv(path: Path) -> None:
    """Load a minimal KEY=VALUE .env file without overriding real env vars."""
    if not path.is_file():
        return
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return

    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        # Real environment variables always win over .env values.
        os.environ.setdefault(key, value)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc


@dataclass
class Config:
    api_key: str = field(default="", repr=False)
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    max_iterations: int = 8
    context_tokens: int = 6000
    recent_messages: int = 12
    protocol: str = "auto"
    timeout: float = 60.0
    temperature: float = 0.2
    user: str = "alice"
    show_thought: bool = False
    sessions_dir: Path = field(default_factory=lambda: Path("data/sessions"))
    docs_dir: Path = field(default_factory=lambda: Path("data/docs"))

    def require_api_key(self) -> str:
        if not self.api_key or self.api_key == PLACEHOLDER_KEY:
            raise ConfigError(
                "OPENAI_API_KEY is not set. Copy .env.example to .env and fill in "
                "your own key, or export OPENAI_API_KEY=... in the environment."
            )
        return self.api_key

    def validate(self) -> None:
        if self.protocol not in VALID_PROTOCOLS:
            raise ConfigError(
                f"MINI_AGENT_PROTOCOL must be one of {sorted(VALID_PROTOCOLS)}, "
                f"got {self.protocol!r}"
            )
        if self.max_iterations < 1:
            raise ConfigError("MINI_AGENT_MAX_ITERATIONS must be >= 1")
        if self.context_tokens < 500:
            raise ConfigError("MINI_AGENT_CONTEXT_TOKENS must be >= 500")
        if self.recent_messages < 2:
            raise ConfigError("MINI_AGENT_RECENT_MESSAGES must be >= 2")
        if self.timeout <= 0:
            raise ConfigError("MINI_AGENT_TIMEOUT must be > 0")


def from_env(dotenv: Path | None = Path(".env")) -> Config:
    """Build a Config from the environment, optionally loading .env first."""
    if dotenv is not None:
        load_dotenv(dotenv)

    protocol = os.getenv("MINI_AGENT_PROTOCOL", "auto").strip().lower() or "auto"
    cfg = Config(
        api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        base_url=os.getenv("OPENAI_BASE_URL", DEFAULT_BASE_URL).strip() or DEFAULT_BASE_URL,
        model=os.getenv("MINI_AGENT_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL,
        max_iterations=_env_int("MINI_AGENT_MAX_ITERATIONS", 8),
        context_tokens=_env_int("MINI_AGENT_CONTEXT_TOKENS", 6000),
        recent_messages=_env_int("MINI_AGENT_RECENT_MESSAGES", 12),
        protocol=protocol,
        timeout=_env_float("MINI_AGENT_TIMEOUT", 60.0),
        temperature=_env_float("MINI_AGENT_TEMPERATURE", 0.2),
        user=os.getenv("MINI_AGENT_USER", "alice").strip() or "alice",
        show_thought=os.getenv("MINI_AGENT_SHOW_THOUGHT", "").lower()
        in {"1", "true", "yes"},
        sessions_dir=Path(os.getenv("MINI_AGENT_SESSIONS_DIR", "data/sessions")),
        docs_dir=Path(os.getenv("MINI_AGENT_DOCS_DIR", "data/docs")),
    )
    cfg.validate()
    return cfg