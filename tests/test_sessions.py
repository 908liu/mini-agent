from __future__ import annotations

from app.storage.session_store import SessionBusy, SessionNotFound
from app.types import Message, ToolCall


def test_create_save_load_roundtrip(manager, store):
    session = manager.create("窗口1")
    session.messages.append(
        Message(
            role="user",
            content='中文、引号"与\n换行都要保留',
        )
    )
    session.todos.append({"id": 1, "text": "买牛奶", "done": False})
    manager.save(session)

    loaded, warnings = manager.load(session.id)
    assert warnings == []
    assert loaded.title == "窗口1"
    assert loaded.messages[0].content == '中文、引号"与\n换行都要保留'
    assert loaded.todos[0]["text"] == "买牛奶"


def test_two_windows_are_isolated(manager):
    window1 = manager.create("查天气")
    window1.messages.append(Message(role="user", content="上海天气"))
    window1.todos.append({"id": 1, "text": "买牛奶", "done": False})
    window1.todo_next_id = 2
    manager.save(window1)

    window2 = manager.create("写周报")
    window2.messages.append(Message(role="user", content="帮我写周报"))
    window2.todos.append({"id": 1, "text": "发周报", "done": False})
    window2.todo_next_id = 2
    manager.save(window2)

    loaded1 = manager.load(window1.id)[0]
    loaded2 = manager.load(window2.id)[0]
    assert [message.content for message in loaded1.messages] == ["上海天气"]
    assert [message.content for message in loaded2.messages] == ["帮我写周报"]
    assert [todo["text"] for todo in loaded1.todos] == ["买牛奶"]
    assert [todo["text"] for todo in loaded2.todos] == ["发周报"]

    # Switching back to window1 must not leak window2 state.
    again = manager.load(window1.id)[0]
    assert len(again.messages) == 1
    assert again.todos[0]["text"] == "买牛奶"


def test_list_contains_both_windows(manager):
    first = manager.create("窗口1")
    second = manager.create("窗口2")
    ids = {session.id for session in manager.list()}
    assert ids == {first.id, second.id}


def test_atomic_write_leaves_no_temp_file(manager, store):
    session = manager.create("窗口1")
    manager.save(session)
    session_dir = store._session_dir(session.id)
    assert not list(session_dir.glob("*.tmp"))


def test_corrupt_json_restores_from_backup(manager, store):
    session = manager.create("窗口1")
    session.messages.append(Message(role="user", content="第一版"))
    manager.save(session)
    session.messages.append(Message(role="assistant", content="第二版"))
    manager.save(session)  # .bak now holds the first version

    path = store._session_path(session.id)
    path.write_text("{broken json", encoding="utf-8")

    loaded, warnings = manager.load(session.id)
    assert any("corrupt" in warning for warning in warnings)
    assert any("restored" in warning for warning in warnings)
    assert loaded.messages[-1].content == "第一版"


def test_corrupt_without_backup_creates_empty_session(manager, store):
    session = manager.create("窗口1")
    store._session_path(session.id).write_text("not json", encoding="utf-8")
    loaded, warnings = manager.load(session.id)
    assert loaded.id == session.id
    assert loaded.messages == []
    assert any("fresh empty" in warning for warning in warnings)


def test_repair_pairing_adds_missing_and_drops_orphans(manager):
    session = manager.create("窗口1")
    assistant = Message(
        role="assistant",
        content="",
        tool_calls=[ToolCall(id="call_a", name="weather", args={})],
    )
    orphan = Message(
        role="tool", content="orphan", tool_call_id="call_b", name="todo"
    )
    session.messages = [Message(role="user", content="hi"), assistant, orphan]
    session.repair_pairing()
    assert session.messages[0].content == "hi"
    assert session.messages[1] is assistant
    assert session.messages[2].role == "tool"
    assert session.messages[2].tool_call_id == "call_a"
    assert "interrupted" in session.messages[2].content
    assert len(session.messages) == 3


def test_lock_is_per_session_and_non_blocking(manager, store):
    session = manager.create("窗口1")
    with store.lock(session.id):
        try:
            with store.lock(session.id, blocking=False):
                raise AssertionError("second lock should not be acquired")
        except SessionBusy:
            pass

    # A different session is independent.
    other = manager.create("窗口2")
    with store.lock(session.id):
        with store.lock(other.id, blocking=False):
            pass


def test_delete_session(manager):
    session = manager.create("窗口1")
    manager.delete(session.id)
    try:
        manager.load(session.id)
    except SessionNotFound:
        pass
    else:
        raise AssertionError("deleted session should not load")


def test_invalid_session_id_is_rejected(manager):
    try:
        manager.load("../escape")
    except SessionNotFound:
        pass
    else:
        raise AssertionError("path-like session id should be rejected")


def test_tool_results_roundtrip(manager):
    session = manager.create("幂等账本")
    session.tool_results["s_test:todo:call_1"] = {
        "status": "succeeded",
        "args_hash": "abc",
        "name": "todo",
        "ok": True,
        "content": "{}",
    }
    manager.save(session)

    loaded, warnings = manager.load(session.id)
    assert warnings == []
    assert loaded.tool_results["s_test:todo:call_1"]["status"] == "succeeded"