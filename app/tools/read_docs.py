"""Read-only document tool restricted to a docs root directory."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from app.tools.registry import ToolSpec
from app.types import ToolContext, ToolResult

_ALLOWED_SUFFIXES = {".md", ".txt"}
_MAX_FILE_BYTES = 100 * 1024
_MAX_LIST_FILES = 100


def _is_inside(root: Path, target: Path) -> bool:
    root_real = os.path.normcase(os.path.realpath(root))
    target_real = os.path.normcase(os.path.realpath(target))
    try:
        return os.path.commonpath([root_real, target_real]) == root_real
    except ValueError:
        return False


def _resolve_doc(root: Path, raw_path: str) -> Path:
    raw_path = raw_path.strip()
    if not raw_path:
        raise ValueError("path is required when action is read")
    if raw_path.startswith(("/", "\\")) or ":" in raw_path:
        raise ValueError("absolute paths are not allowed")
    if any(part == ".." for part in Path(raw_path).parts):
        raise ValueError("path traversal is not allowed")

    candidate = root / raw_path
    if not _is_inside(root, candidate):
        raise ValueError("path escapes the docs directory")
    return candidate.resolve()


def read_docs(args: dict[str, Any], context: ToolContext) -> ToolResult:
    root = context.docs_root.resolve()
    action = str(args["action"])

    if action == "list":
        if not root.is_dir():
            payload = {"files": [], "count": 0, "note": "docs directory is missing"}
            return ToolResult(True, json.dumps(payload, ensure_ascii=False))
        files = sorted(
            path.relative_to(root).as_posix()
            for path in root.rglob("*")
            if path.is_file()
            and path.suffix.lower() in _ALLOWED_SUFFIXES
            and _is_inside(root, path)
        )
        payload = {
            "files": files[:_MAX_LIST_FILES],
            "count": len(files),
            "truncated": len(files) > _MAX_LIST_FILES,
        }
        return ToolResult(True, json.dumps(payload, ensure_ascii=False))

    if action == "read":
        raw_path = str(args.get("path", ""))
        try:
            target = _resolve_doc(root, raw_path)
        except ValueError as exc:
            return ToolResult(False, f"ERROR read_docs_error: {exc}", "read_docs_error")

        if target.suffix.lower() not in _ALLOWED_SUFFIXES:
            return ToolResult(
                False,
                "ERROR read_docs_error: only .md and .txt files are readable",
                "read_docs_error",
            )
        if not target.is_file():
            return ToolResult(
                False,
                f"ERROR read_docs_error: file {raw_path!r} was not found",
                "read_docs_error",
            )
        try:
            size = target.stat().st_size
        except OSError as exc:
            return ToolResult(
                False,
                f"ERROR read_docs_error: cannot stat file: {exc}",
                "read_docs_error",
            )
        if size > _MAX_FILE_BYTES:
            return ToolResult(
                False,
                f"ERROR read_docs_error: file exceeds {_MAX_FILE_BYTES} bytes",
                "read_docs_error",
            )

        try:
            text = target.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return ToolResult(
                False,
                f"ERROR read_docs_error: cannot read file: {exc}",
                "read_docs_error",
            )
        if "\x00" in text:
            return ToolResult(
                False,
                "ERROR read_docs_error: file contains NUL bytes",
                "read_docs_error",
            )

        max_chars = int(args.get("max_chars", 4000))
        max_chars = max(500, min(8000, max_chars))
        truncated = len(text) > max_chars
        if truncated:
            head_length = int(max_chars * 0.75)
            tail_length = max_chars - head_length
            text = (
                text[:head_length]
                + "\n...[truncated]...\n"
                + text[-tail_length:]
            )

        relative = Path(os.path.relpath(target, root)).as_posix()
        header = f"FILE: {relative}\n\n"
        if truncated:
            header += f"(content truncated to {max_chars} chars)\n\n"
        return ToolResult(True, header + text)

    return ToolResult(
        False,
        f"ERROR read_docs_error: unknown action {action!r}",
        "read_docs_error",
    )


SPEC = ToolSpec(
    name="read_docs",
    description=(
        "List or read Markdown/text documents under the docs directory. "
        "Use action=list to see available files, or action=read with a relative path."
    ),
    parameters={
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "description": "list or read.",
                "enum": ["list", "read"],
            },
            "path": {
                "type": "string",
                "description": "Relative path under the docs directory, required for read.",
                "maxLength": 200,
            },
            "max_chars": {
                "type": "integer",
                "description": "Maximum characters returned for read (500-8000).",
                "minimum": 500,
                "maximum": 8000,
                "default": 4000,
            },
        },
        "required": ["action"],
        "additionalProperties": False,
    },
    handler=read_docs,
    side_effect=False,
    idempotent=True,
)