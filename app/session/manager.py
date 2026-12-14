"""Session lifecycle: create, list, load, save, rename, delete, lock.

A session is one independent conversation window. All per-window state,
including todos, lives on the Session object and in its own storage directory.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from app.storage.session_store import SessionStore
from app.types import Session


class SessionManager:
    def __init__(self, store: SessionStore) -> None:
        self.store = store

    def create(self, title: str = "") -> Session:
        return self.store.create(title)

    def list(self) -> list[Session]:
        return self.store.list()

    def load(self, sid: str) -> tuple[Session, list[str]]:
        return self.store.load_with_warnings(sid)

    def save(self, session: Session) -> None:
        self.store.save(session)

    def rename(self, session: Session, title: str) -> Session:
        session.title = title.strip() or session.title
        self.store.save(session)
        return session

    def delete(self, sid: str) -> None:
        self.store.delete(sid)

    def trace_path(self, sid: str):
        return self.store.trace_path(sid)

    @contextmanager
    def lock(self, sid: str, *, blocking: bool = True) -> Iterator[None]:
        with self.store.lock(sid, blocking=blocking):
            yield