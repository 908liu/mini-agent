"""File-backed session storage.

Layout:
    <root>/<session_id>/session.json
    <root>/<session_id>/session.json.bak
    <root>/<session_id>/trace.jsonl

Only one process is supported. Within the process, a per-session lock keeps
concurrent runs from interleaving writes.
"""

from __future__ import annotations

import re
import shutil
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator

from app.storage.files import atomic_write_json, read_json
from app.types import Session, now_iso

_SESSION_ID_RE = re.compile(r"^s_[0-9A-Za-z_]+$")


class SessionNotFound(KeyError):
    pass


class SessionBusy(RuntimeError):
    pass


class SessionStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    # ---------------------------------------------------------- paths
    @staticmethod
    def _validate_sid(sid: str) -> None:
        if not _SESSION_ID_RE.match(sid or ""):
            raise SessionNotFound(f"invalid session id: {sid!r}")

    def _session_dir(self, sid: str) -> Path:
        self._validate_sid(sid)
        return self.root / sid

    def _session_path(self, sid: str) -> Path:
        return self._session_dir(sid) / "session.json"

    def trace_path(self, sid: str) -> Path:
        return self._session_dir(sid) / "trace.jsonl"

    # ---------------------------------------------------------- CRUD
    def create(self, title: str = "") -> Session:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        sid = f"s_{stamp}_{uuid.uuid4().hex[:6]}"
        while self._session_dir(sid).exists():
            sid = f"s_{stamp}_{uuid.uuid4().hex[:6]}"
        now = now_iso()
        session = Session(
            id=sid,
            title=(title or "").strip() or "未命名",
            created_at=now,
            updated_at=now,
        )
        self.save(session)
        return session

    def save(self, session: Session) -> None:
        self._validate_sid(session.id)
        session.repair_pairing()
        session.updated_at = now_iso()
        atomic_write_json(self._session_path(session.id), session.to_dict())

    def load(self, sid: str) -> Session:
        session, _warnings = self.load_with_warnings(sid)
        return session

    def load_with_warnings(self, sid: str) -> tuple[Session, list[str]]:
        """Load a session, recovering from corrupted JSON when possible."""
        path = self._session_path(sid)
        warnings: list[str] = []
        if not path.is_file():
            raise SessionNotFound(sid)

        try:
            return Session.from_dict(read_json(path), fallback_id=sid), warnings
        except (OSError, ValueError, KeyError, TypeError) as exc:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            corrupt = path.with_name(f"session.json.corrupt-{stamp}")
            try:
                path.replace(corrupt)
            except OSError:
                pass
            warnings.append(
                f"session {sid} was corrupt ({type(exc).__name__}); "
                f"backed up as {corrupt.name}"
            )

        backup = path.with_name("session.json.bak")
        if backup.is_file():
            try:
                session = Session.from_dict(read_json(backup), fallback_id=sid)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                warnings.append(f"backup was unreadable too ({type(exc).__name__})")
            else:
                warnings.append("restored from session.json.bak")
                self.save(session)
                return session, warnings

        now = now_iso()
        session = Session(
            id=sid,
            title="已恢复的空会话",
            created_at=now,
            updated_at=now,
        )
        self.save(session)
        warnings.append("created a fresh empty session")
        return session, warnings

    def list(self) -> list[Session]:
        sessions: list[Session] = []
        if not self.root.is_dir():
            return sessions
        for entry in sorted(self.root.iterdir()):
            if not entry.is_dir() or not _SESSION_ID_RE.match(entry.name):
                continue
            if not (entry / "session.json").is_file():
                continue
            try:
                session, _warnings = self.load_with_warnings(entry.name)
            except SessionNotFound:
                continue
            sessions.append(session)
        # Stable window numbering: oldest first.
        sessions.sort(key=lambda item: (item.created_at, item.id))
        return sessions

    def delete(self, sid: str) -> None:
        target = self._session_dir(sid)
        if target.is_dir():
            shutil.rmtree(target)

    # ---------------------------------------------------------- locking
    def _lock_for(self, sid: str) -> threading.Lock:
        with self._locks_guard:
            return self._locks.setdefault(sid, threading.Lock())

    @contextmanager
    def lock(self, sid: str, *, blocking: bool = True) -> Iterator[None]:
        lock = self._lock_for(sid)
        acquired = lock.acquire(blocking=blocking)
        if not acquired:
            raise SessionBusy(f"session {sid} is busy")
        try:
            yield
        finally:
            lock.release()