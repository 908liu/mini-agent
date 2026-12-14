"""Interactive CLI with multiple independent session windows."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app import __version__
from app.agent.llm import OpenAIChatClient
from app.agent.runtime import AgentRuntime
from app.config import Config, ConfigError, from_env
from app.session.manager import SessionManager
from app.storage.session_store import (
    SessionBusy,
    SessionNotFound,
    SessionStore,
)
from app.tools import build_default_registry
from app.tracing.logger import TraceLogger
from app.types import Session

_HELP = """命令：
  /new [标题]        新建窗口
  /list              列出所有窗口
  /switch <序号|id>  切换窗口
  /history [n]       查看当前窗口最近 n 条消息
  /trace [n]         查看当前窗口最近 n 条 trace
  /rename <标题>     重命名当前窗口
  /delete <序号|id>  删除窗口（需输入 yes 确认）
  /help              显示帮助
  /quit              退出"""


class CommandError(ValueError):
    pass


def configure_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mini-agent",
        description="A minimal tool-using Agent runtime implemented from scratch.",
    )
    parser.add_argument(
        "--version", action="version", version=f"mini-agent {__version__}"
    )
    parser.add_argument("--user", default=None, help="User name shown in the prompt")
    parser.add_argument("--session", default=None, help="Session id to resume")
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument(
        "--protocol", choices=["auto", "native", "text"], default=None
    )
    parser.add_argument("--max-iterations", type=int, default=None)
    parser.add_argument("--context-tokens", type=int, default=None)
    parser.add_argument("--recent-messages", type=int, default=None)
    parser.add_argument("--sessions-dir", default=None)
    parser.add_argument("--docs-dir", default=None)
    parser.add_argument(
        "--show-thought",
        action="store_true",
        help="Print the model's extracted thought in the live trace",
    )
    return parser


def apply_overrides(config: Config, args: argparse.Namespace) -> Config:
    if args.user:
        config.user = args.user
    if args.model:
        config.model = args.model
    if args.base_url:
        config.base_url = args.base_url
    if args.protocol:
        config.protocol = args.protocol
    if args.max_iterations is not None:
        config.max_iterations = args.max_iterations
    if args.context_tokens is not None:
        config.context_tokens = args.context_tokens
    if args.recent_messages is not None:
        config.recent_messages = args.recent_messages
    if args.sessions_dir:
        config.sessions_dir = Path(args.sessions_dir)
    if args.docs_dir:
        config.docs_dir = Path(args.docs_dir)
    if args.show_thought:
        config.show_thought = True
    config.validate()
    return config


def resolve_session_reference(
    reference: str, sessions: list[Session]
) -> Session:
    ref = (reference or "").strip()
    if not ref:
        raise CommandError("会话引用为空")
    if ref.isdigit():
        index = int(ref)
        if not 1 <= index <= len(sessions):
            raise CommandError(f"序号必须在 1..{len(sessions)} 之间")
        return sessions[index - 1]

    exact = [session for session in sessions if session.id == ref]
    if exact:
        return exact[0]

    title_matches = [session for session in sessions if session.title == ref]
    if len(title_matches) == 1:
        return title_matches[0]

    matches = [
        session
        for session in sessions
        if session.id.startswith(ref) or session.id.endswith(ref)
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise CommandError(f"会话引用 {ref!r} 不唯一，请使用完整 id")
    raise CommandError(f"未找到会话 {ref!r}")


def format_session_list(sessions: list[Session], current_id: str) -> str:
    if not sessions:
        return "（暂无会话）"
    lines = ["序号  ID                          标题          消息  更新时间  当前"]
    for index, session in enumerate(sessions, 1):
        title = session.title.replace("\n", " ")[:12]
        mark = "*" if session.id == current_id else ""
        lines.append(
            f"{index:>3}  {session.id:<26} {title:<12} {len(session.messages):>4}  "
            f"{session.updated_at}  {mark}"
        )
    return "\n".join(lines)


def format_history(session: Session, limit: int = 20) -> str:
    messages = (
        session.messages[-limit:] if limit and limit > 0 else session.messages
    )
    lines: list[str] = []
    for message in messages:
        if message.role == "user":
            if message.meta.get("kind") == "tool_observation":
                lines.append(f"[tool-result] {message.content[:300]}")
            else:
                lines.append(f"[user] {message.content[:500]}")
        elif message.role == "assistant":
            if message.tool_calls:
                calls = ", ".join(
                    f"{call.name}("
                    f"{json.dumps(call.args, ensure_ascii=False)})"
                    for call in message.tool_calls
                )
                lines.append(f"[assistant] -> {calls}")
            else:
                lines.append(f"[assistant] {message.content[:500]}")
            thought = str(message.meta.get("thought") or "").strip()
            if thought:
                lines.append(f"  [thought] {thought[:300]}")
        elif message.role == "tool":
            lines.append(f"[tool:{message.name}] {message.content[:300]}")
    if not lines:
        return "（暂无历史）"
    return "\n".join(lines)


def format_trace_events(events: list[dict]) -> str:
    if not events:
        return "（暂无 trace）"
    lines: list[str] = []
    for event in events:
        detail = json.dumps(
            event.get("data") or {}, ensure_ascii=False
        )
        if len(detail) > 300:
            detail = detail[:300] + "..."
        lines.append(
            f"{event.get('ts', '')} {event.get('kind', '')} {detail}"
        )
    return "\n".join(lines)


def _next_window_title(sessions: list[Session]) -> str:
    number = len(sessions) + 1
    existing = {session.title for session in sessions}
    while f"窗口{number}" in existing:
        number += 1
    return f"窗口{number}"


def _parse_limit(argument: str, default: int) -> int:
    if not argument:
        return default
    try:
        value = int(argument)
    except ValueError:
        return default
    return max(1, min(200, value))


def handle_command(
    line: str,
    current: Session,
    manager: SessionManager,
    runtime: AgentRuntime,
    config: Config,
    confirm=input,
) -> tuple[Session, bool]:
    parts = line.split(maxsplit=1)
    command = parts[0].lower()
    argument = parts[1].strip() if len(parts) > 1 else ""

    if command in {"/quit", "/exit"}:
        return current, True

    if command == "/help":
        print(_HELP)
        return current, False

    if command == "/new":
        manager.save(current)
        sessions = manager.list()
        title = argument or _next_window_title(sessions)
        current = manager.create(title)
        print(f"已新建会话：{current.title} ({current.id})")
        return current, False

    if command == "/list":
        print(format_session_list(manager.list(), current.id))
        return current, False

    if command == "/switch":
        if not argument:
            print("用法：/switch <序号|id>")
            return current, False
        sessions = manager.list()
        try:
            target = resolve_session_reference(argument, sessions)
        except CommandError as exc:
            print(f"错误：{exc}")
            return current, False
        if target.id == current.id:
            print("已经在当前会话。")
            return current, False
        manager.save(current)
        try:
            loaded, warnings = manager.load(target.id)
        except SessionNotFound as exc:
            print(f"错误：{exc}")
            return current, False
        for warning in warnings:
            print(f"[warn] {warning}")
        print(f"已切换到：{loaded.title} ({loaded.id})")
        return loaded, False

    if command == "/history":
        print(format_history(current, _parse_limit(argument, 20)))
        return current, False

    if command == "/trace":
        limit = _parse_limit(argument, 20)
        events = TraceLogger.read_tail(
            manager.trace_path(current.id), limit
        )
        print(format_trace_events(events))
        return current, False

    if command == "/rename":
        if not argument:
            print("用法：/rename <标题>")
            return current, False
        current = manager.rename(current, argument)
        print(f"已重命名为：{current.title}")
        return current, False

    if command == "/delete":
        if not argument:
            print("用法：/delete <序号|id>")
            return current, False
        sessions = manager.list()
        try:
            target = resolve_session_reference(argument, sessions)
        except CommandError as exc:
            print(f"错误：{exc}")
            return current, False
        answer = confirm(
            f"确认删除 {target.title} ({target.id})? 输入 yes 确认: "
        ).strip().lower()
        if answer != "yes":
            print("已取消。")
            return current, False
        manager.delete(target.id)
        print(f"已删除：{target.id}")
        if target.id == current.id:
            remaining = manager.list()
            if remaining:
                current = remaining[0]
                print(
                    f"已切换到：{current.title} ({current.id})"
                )
            else:
                current = manager.create(_next_window_title(remaining))
                print(
                    f"已新建会话：{current.title} ({current.id})"
                )
        return current, False

    print(f"未知命令：{command}。输入 /help 查看命令。")
    return current, False


def repl(
    config: Config,
    manager: SessionManager,
    runtime: AgentRuntime,
    current: Session,
) -> int:
    while True:
        try:
            line = input(f"[{config.user}@{current.id}] > ")
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            return 0

        line = line.strip()
        if not line:
            continue

        if line.startswith("/"):
            current, should_quit = handle_command(
                line, current, manager, runtime, config
            )
            if should_quit:
                return 0
            continue

        try:
            with manager.lock(current.id):
                session, warnings = manager.load(current.id)
                for warning in warnings:
                    print(f"[warn] {warning}")
                result = runtime.run(session, line)
                current = session
        except SessionBusy as exc:
            print(f"错误：{exc}")
            continue
        except KeyboardInterrupt:
            print("\n已中断，当前会话已保存。")
            return 0
        except Exception as exc:  # noqa: BLE001 - CLI must not crash
            print(f"执行失败：{type(exc).__name__}: {exc}")
            continue

        print()
        print(f"Agent: {result.final_text}")
        if result.stopped_reason != "final":
            print(f"（stopped: {result.stopped_reason}）")
        print()


def _initial_session(
    manager: SessionManager, reference: str | None
) -> Session:
    sessions = manager.list()
    if reference:
        return resolve_session_reference(reference, sessions)
    if sessions:
        return sessions[0]
    return manager.create("窗口1")


def main(argv: list[str] | None = None) -> int:
    configure_stdout()
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = apply_overrides(from_env(), args)
    except ConfigError as exc:
        print(f"配置错误：{exc}")
        return 2

    try:
        api_key = config.require_api_key()
    except ConfigError as exc:
        print(f"配置错误：{exc}")
        print(
            "提示：复制 .env.example 为 .env 并填写 OPENAI_API_KEY，"
            "或设置同名环境变量。"
        )
        return 2

    store = SessionStore(config.sessions_dir)
    manager = SessionManager(store)
    registry = build_default_registry()
    llm = OpenAIChatClient(
        api_key=api_key,
        base_url=config.base_url,
        model=config.model,
        timeout=config.timeout,
        temperature=config.temperature,
    )
    runtime = AgentRuntime(
        config=config,
        llm=llm,
        registry=registry,
        sessions=manager,
        echo=print,
    )

    try:
        current = _initial_session(manager, args.session)
    except (CommandError, SessionNotFound) as exc:
        print(f"错误：{exc}")
        llm.close()
        return 2

    print(f"mini-agent {__version__} | user={config.user} | model={config.model}")
    print(f"当前会话：{current.title} ({current.id})")
    print("输入 /help 查看命令，/quit 退出。\n")

    try:
        return repl(config, manager, runtime, current)
    finally:
        llm.close()


if __name__ == "__main__":
    raise SystemExit(main())