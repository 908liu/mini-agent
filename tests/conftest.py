from __future__ import annotations

from pathlib import Path

import pytest

from app.agent.runtime import AgentRuntime
from app.config import Config
from app.session.manager import SessionManager
from app.storage.session_store import SessionStore
from app.tools import build_default_registry
from tests.fakes import ScriptedLLM


@pytest.fixture
def config(tmp_path: Path) -> Config:
    cfg = Config(
        api_key="test-key",
        base_url="http://fake.local/v1",
        model="fake-model",
        sessions_dir=tmp_path / "sessions",
        docs_dir=Path("data/docs"),
    )
    cfg.validate()
    return cfg


@pytest.fixture
def store(config: Config) -> SessionStore:
    return SessionStore(config.sessions_dir)


@pytest.fixture
def manager(store: SessionStore) -> SessionManager:
    return SessionManager(store)


@pytest.fixture
def runtime_factory(config: Config, manager: SessionManager):
    def factory(script, *, echo=None):
        llm = ScriptedLLM(script)
        runtime = AgentRuntime(
            config=config,
            llm=llm,
            registry=build_default_registry(),
            sessions=manager,
            echo=echo,
        )
        return runtime, llm

    return factory