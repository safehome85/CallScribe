"""Tests for SQLite + FTS5 storage layer."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.db import Database  # noqa: E402


@pytest.fixture()
def db(tmp_path: Path) -> Database:
    database = Database(tmp_path / "callscribe.db")
    database.init_db()
    return database


@pytest.fixture()
def meeting(db: Database) -> dict:
    return db.create_meeting(
        title="Планирование спринта",
        started_at="2026-12-17T10:00:00+00:00",
        app_source="zoom",
    )


# ---------------------------------------------------------------------------
# Schema / connection setup
# ---------------------------------------------------------------------------


def test_init_db_creates_all_tables(db: Database) -> None:
    with db.connect() as conn:
        names = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table')"
            ).fetchall()
        }
    assert {"meetings", "segments", "ai_notes", "chat_messages", "segments_fts"} <= names


def test_wal_mode_and_foreign_keys_enabled(db: Database) -> None:
    with db.connect() as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1


def test_init_db_is_idempotent(db: Database) -> None:
    db.init_db()
    db.init_db()
    assert db.list_meetings() == []


def test_memory_database_works() -> None:
    mem = Database(":memory:")
    mem.init_db()
    try:
        m = mem.create_meeting("Memory meeting")
        assert mem.get_meeting(m["id"])["title"] == "Memory meeting"
        mem.close()
        with pytest.raises(RuntimeError):
            mem.get_meeting(m["id"])
    finally:
        mem.close()


def test_memory_database_usable_from_another_thread() -> None:
    import threading

    mem = Database(":memory:")
    mem.init_db()
    try:
        m = mem.create_meeting("Thread meeting")
        result: list[dict] = []
        thread = threading.Thread(
            target=lambda: result.append(mem.get_meeting(m["id"]))
        )
        thread.start()
        thread.join()
        assert result and result[0]["title"] == "Thread meeting"
    finally:
        mem.close()


def test_fts_update_trigger_keeps_index_in_sync(db: Database, meeting: dict) -> None:
    seg = db.add_segment(meeting["id"], "Вы", "mic", 0, 100, "старый текст")
    with db.connect() as conn:
        conn.execute(
            "UPDATE segments SET raw_text = ? WHERE id = ?", ("новый термин", seg["id"])
        )
    assert db.search_segments("старый") == []
    assert len(db.search_segments("новый")) == 1


# ---------------------------------------------------------------------------
# Meetings CRUD
# ---------------------------------------------------------------------------


def test_create_and_get_meeting(db: Database) -> None:
    created = db.create_meeting(
        title="Sync",
        started_at="2026-12-17T09:00:00+00:00",
        app_source="meet",
        status="recording",
    )
    assert created["id"]
    assert created["title"] == "Sync"
    assert created["started_at"] == "2026-12-17T09:00:00+00:00"
    assert created["ended_at"] is None
    assert created["duration_sec"] == 0
    assert created["app_source"] == "meet"
    assert created["audio_path"] is None
    assert created["markdown_path"] is None
    assert created["status"] == "recording"

    loaded = db.get_meeting(created["id"])
    assert loaded == created


def test_get_missing_meeting_returns_none(db: Database) -> None:
    assert db.get_meeting("does-not-exist") is None


def test_create_meeting_defaults_started_at(db: Database) -> None:
    m = db.create_meeting(title="Без даты")
    assert m["started_at"]
    assert "T" in m["started_at"]
    with db.connect() as conn:
        # Default status is recording
        assert m["status"] == "recording"


def test_list_meetings_ordering_and_filter(db: Database) -> None:
    m1 = db.create_meeting(
        title="Old", started_at="2026-12-15T10:00:00+00:00", status="ready"
    )
    m2 = db.create_meeting(
        title="New", started_at="2026-12-17T10:00:00+00:00", status="ready"
    )
    m3 = db.create_meeting(
        title="Active", started_at="2026-12-16T10:00:00+00:00", status="recording"
    )

    all_ids = [m["id"] for m in db.list_meetings()]
    assert all_ids == [m2["id"], m3["id"], m1["id"]]

    ready_ids = [m["id"] for m in db.list_meetings(status="ready")]
    assert ready_ids == [m2["id"], m1["id"]]

    limited = db.list_meetings(limit=1, offset=1)
    assert [m["id"] for m in limited] == [m3["id"]]


def test_update_meeting(db: Database, meeting: dict) -> None:
    updated = db.update_meeting(
        meeting["id"],
        title="Итоги спринта",
        ended_at="2026-12-17T10:45:00+00:00",
        duration_sec=2700,
        audio_path="/tmp/meeting.m4a",
        markdown_path="/tmp/meeting.md",
        status="ready",
    )
    assert updated is not None
    assert updated["title"] == "Итоги спринта"
    assert updated["ended_at"] == "2026-12-17T10:45:00+00:00"
    assert updated["duration_sec"] == 2700
    assert updated["audio_path"] == "/tmp/meeting.m4a"
    assert updated["markdown_path"] == "/tmp/meeting.md"
    assert updated["status"] == "ready"
    assert db.get_meeting(meeting["id"]) == updated


def test_update_missing_meeting_returns_none(db: Database) -> None:
    assert db.update_meeting("nope", title="x") is None


def test_update_meeting_rejects_unknown_fields(db: Database, meeting: dict) -> None:
    with pytest.raises(ValueError):
        db.update_meeting(meeting["id"], nope="x")
    with pytest.raises(ValueError):
        db.update_meeting(meeting["id"], id="other")


# ---------------------------------------------------------------------------
# Segments & cascade
# ---------------------------------------------------------------------------


def test_add_and_get_segments_ordered(db: Database, meeting: dict) -> None:
    s2 = db.add_segment(
        meeting["id"], "Собеседник", "system", 2000, 4000, "Второй сегмент", language="ru"
    )
    s1 = db.add_segment(
        meeting["id"], "Вы", "mic", 0, 1500, "Первый сегмент", clean_text="Первый сегмент.", language="ru"
    )
    s3 = db.add_segment(
        meeting["id"], "Вы", "mic", 4000, 5000, "Third segment", language="en"
    )
    segments = db.get_segments(meeting["id"])
    assert [s["id"] for s in segments] == [s1["id"], s2["id"], s3["id"]]
    assert segments[0]["speaker"] == "Вы"
    assert segments[0]["channel"] == "mic"
    assert segments[0]["clean_text"] == "Первый сегмент."
    assert segments[1]["speaker"] == "Собеседник"
    assert segments[1]["language"] == "ru"


def test_segment_requires_existing_meeting(db: Database) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        db.add_segment("missing", "Вы", "mic", 0, 100, "text")


def test_delete_meeting_cascades_segments_notes_chat(db: Database, meeting: dict) -> None:
    db.add_segment(meeting["id"], "Вы", "mic", 0, 1000, "Уникальное слово")
    db.save_ai_notes(
        meeting["id"],
        summary="Summary",
        decisions=["d1"],
        action_items=[{"owner": "Вы", "task": "Do it", "deadline": None}],
        model_used="vllm/deepseek-latest",
    )
    db.add_chat_message(meeting["id"], "user", "Question")

    with db.connect() as conn:
        fts_rowid = conn.execute(
            "SELECT id AS rowid FROM segments WHERE meeting_id = ?", (meeting["id"],)
        ).fetchone()["rowid"]
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM segments_fts WHERE rowid = ?", (fts_rowid,)
            ).fetchone()[0]
            == 1
        )
        conn.execute("DELETE FROM meetings WHERE id = ?", (meeting["id"],))
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM segments_fts WHERE rowid = ?", (fts_rowid,)
            ).fetchone()[0]
            == 0
        )

    assert db.get_meeting(meeting["id"]) is None
    assert db.get_segments(meeting["id"]) == []
    assert db.get_ai_notes(meeting["id"]) is None
    assert db.get_chat_messages(meeting["id"]) == []
    assert db.search_segments("Уникальное") == []


def test_delete_meeting_method(db: Database, meeting: dict) -> None:
    assert db.delete_meeting(meeting["id"]) is True
    assert db.delete_meeting(meeting["id"]) is False
    assert db.get_meeting(meeting["id"]) is None


def test_mixed_timezone_ordering(db: Database) -> None:
    # 07:00+05:00 == 02:00 UTC (older) vs 06:00 UTC (newer)
    older = db.create_meeting("A", started_at="2026-12-17T07:00:00+05:00")
    newer = db.create_meeting("B", started_at="2026-12-17T06:00:00+00:00")
    assert [m["id"] for m in db.list_meetings()] == [newer["id"], older["id"]]


# ---------------------------------------------------------------------------
# AI notes
# ---------------------------------------------------------------------------


def test_save_and_get_ai_notes(db: Database, meeting: dict) -> None:
    decisions = ["Перейти на PostgreSQL", "Релиз в пятницу"]
    action_items = [
        {"owner": "Вы", "task": "Подготовить миграцию", "deadline": "2026-12-20"}
    ]
    saved = db.save_ai_notes(
        meeting["id"],
        summary="Обсудили миграцию и релиз.",
        decisions=decisions,
        action_items=action_items,
        model_used="vllm/deepseek-latest",
    )
    assert saved["id"]
    assert saved["meeting_id"] == meeting["id"]
    assert saved["summary"] == "Обсудили миграцию и релиз."
    assert '"Перейти на PostgreSQL"' in saved["decisions_json"]
    assert '"Подготовить миграцию"' in saved["action_items_json"]
    assert saved["model_used"] == "vllm/deepseek-latest"
    assert saved["created_at"]

    note = db.get_ai_notes(meeting["id"])
    assert note == saved


def test_ai_notes_accept_json_strings_and_latest_wins(db: Database, meeting: dict) -> None:
    db.save_ai_notes(
        meeting["id"],
        summary="old",
        decisions='["a"]',
        action_items="[]",
        created_at="2026-12-17T11:00:00+00:00",
    )
    newer = db.save_ai_notes(
        meeting["id"],
        summary="new",
        decisions=["b"],
        action_items=[],
        created_at="2026-12-17T12:00:00+00:00",
    )
    assert newer["decisions_json"] == '["b"]'
    assert newer["action_items_json"] == "[]"
    note = db.get_ai_notes(meeting["id"])
    assert note is not None
    assert note["summary"] == "new"


def test_ai_notes_plain_string_is_valid_json(db: Database, meeting: dict) -> None:
    saved = db.save_ai_notes(
        meeting["id"], decisions="Релиз в пятницу", action_items=""
    )
    assert saved["decisions_json"] == '"Релиз в пятницу"'
    assert saved["action_items_json"] == '""'
    import json

    assert json.loads(saved["decisions_json"]) == "Релиз в пятницу"
    assert json.loads(saved["action_items_json"]) == ""


def test_ai_notes_requires_existing_meeting(db: Database) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        db.save_ai_notes("missing", summary="x")


def test_get_ai_notes_missing_returns_none(db: Database, meeting: dict) -> None:
    assert db.get_ai_notes(meeting["id"]) is None


# ---------------------------------------------------------------------------
# Chat messages
# ---------------------------------------------------------------------------


def test_chat_messages_scoped_and_global(db: Database, meeting: dict) -> None:
    other = db.create_meeting("Other", started_at="2026-12-17T09:00:00+00:00")

    g1 = db.add_chat_message(None, "user", "Глобальный вопрос")
    g2 = db.add_chat_message(None, "assistant", "Глобальный ответ")
    m1 = db.add_chat_message(meeting["id"], "user", "Вопрос по встрече")
    o1 = db.add_chat_message(other["id"], "assistant", "Ответ по другой")

    global_msgs = db.get_chat_messages()
    assert [m["id"] for m in global_msgs] == [g1["id"], g2["id"]]
    assert all(m["meeting_id"] is None for m in global_msgs)

    meeting_msgs = db.get_chat_messages(meeting["id"])
    assert [m["id"] for m in meeting_msgs] == [m1["id"]]
    assert meeting_msgs[0]["role"] == "user"
    assert meeting_msgs[0]["content"] == "Вопрос по встрече"

    assert [m["id"] for m in db.get_chat_messages(other["id"])] == [o1["id"]]


def test_chat_messages_limit_returns_latest(db: Database, meeting: dict) -> None:
    for i in range(5):
        db.add_chat_message(meeting["id"], "user", f"m{i}")
    msgs = db.get_chat_messages(meeting["id"], limit=2)
    assert [m["content"] for m in msgs] == ["m3", "m4"]
    assert db.get_chat_messages(meeting["id"], limit=0) == []
    assert db.list_meetings(limit=0) == []
    assert db.list_meetings(limit=-1) == []


def test_chat_message_foreign_key(db: Database) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        db.add_chat_message("missing-meeting", "user", "hi")


# ---------------------------------------------------------------------------
# FTS5 search
# ---------------------------------------------------------------------------


def _seed_transcript(db: Database, title: str) -> str:
    m = db.create_meeting(
        title=title, started_at="2026-12-17T10:00:00+00:00", status="ready"
    )
    db.add_segment(
        m["id"],
        "Собеседник",
        "system",
        0,
        3000,
        "Нужно задеплоить backend на Kubernetes и настроить CI/CD пайплайн",
        language="mixed",
    )
    db.add_segment(
        m["id"],
        "Вы",
        "mic",
        3000,
        6000,
        "Спринт бойынша бэклогты жаңартып, API интеграциясын келісеміз",
        language="kk",
    )
    db.add_segment(
        m["id"],
        "Вы",
        "mic",
        6000,
        9000,
        "Обсудим Docker образы и миграции базы данных на следующей встрече",
        language="ru",
    )
    db.add_segment(
        m["id"],
        "Собеседник",
        "system",
        9000,
        12000,
        "Please review the pull request and update the documentation",
        language="en",
    )
    return m["id"]


def test_search_russian(db: Database) -> None:
    meeting_id = _seed_transcript(db, "Техническая встреча")
    results = db.search_segments("миграции")
    assert len(results) == 1
    assert results[0]["meeting_id"] == meeting_id
    assert results[0]["meeting_title"] == "Техническая встреча"
    assert "миграции" in results[0]["raw_text"]
    assert "[" in results[0]["snippet"]
    # prefix search catches inflections
    assert db.search_segments("миграц")


def test_search_kazakh(db: Database) -> None:
    meeting_id = _seed_transcript(db, "Күнделікті sync")
    results = db.search_segments("бэклогты")
    assert len(results) == 1
    assert results[0]["meeting_id"] == meeting_id
    assert results[0]["language"] == "kk"
    # Kazakh-specific letters are indexed
    assert len(db.search_segments("жаңартып")) == 1
    assert len(db.search_segments("келісеміз")) == 1
    assert db.search_segments("орысшажоқ") == []


def test_search_english_it_terms(db: Database) -> None:
    meeting_id = _seed_transcript(db, "Tech sync")
    assert [r["meeting_id"] for r in db.search_segments("Kubernetes")] == [meeting_id]
    assert [r["meeting_id"] for r in db.search_segments("pull request")] == [meeting_id]
    assert [r["meeting_id"] for r in db.search_segments("docker")] == [meeting_id]
    # case-insensitive
    assert len(db.search_segments("kUbErNeTeS")) == 1
    assert db.search_segments("nonexistentterm") == []


def test_search_clean_text_is_indexed(db: Database, meeting: dict) -> None:
    db.add_segment(
        meeting["id"],
        "Вы",
        "mic",
        0,
        1000,
        "задеплоили кафку",
        clean_text="задеплоили Kafka",
        language="ru",
    )
    assert len(db.search_segments("Kafka")) == 1
    assert len(db.search_segments("кафку")) == 1


def test_search_special_fts_characters_are_safe(db: Database, meeting: dict) -> None:
    db.add_segment(
        meeting["id"], "Вы", "mic", 0, 1000, "Работаем с API и CI/CD пайплайном"
    )
    # Characters that are FTS5 syntax must never raise OperationalError
    dangerous_queries = [
        '"',
        '""',
        "*",
        "(",
        ")",
        "AND",
        "OR",
        "NOT",
        "NEAR",
        "API AND",
        "API OR CI",
        "API*",
        '"unterminated quote',
        "foo:bar",
        "api - cd",
        "^api",
        "+api",
        "API +",
        "'; DROP TABLE meetings; --",
        "🙂",
        "   ",
        "",
        "_",
        "__",
        "api _ deploy",
    ]
    for query in dangerous_queries:
        results = db.search_segments(query)
        assert isinstance(results, list)

    # Genuine tokens from dangerous-looking input still match safely
    assert len(db.search_segments("CI/CD")) == 1
    assert len(db.search_segments("API CI")) == 1
    # FTS operators are treated as literal terms, not syntax
    assert db.search_segments("API OR CI") == []
    assert len(db.search_segments('"API"')) == 1
    assert db.search_segments("'; DROP TABLE meetings; --") == []

    # DB is intact
    with db.connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM meetings").fetchone()[0] == 1


def test_search_limit_and_ranking(db: Database) -> None:
    m1 = db.create_meeting("A", started_at="2026-12-15T10:00:00+00:00")
    m2 = db.create_meeting("B", started_at="2026-12-16T10:00:00+00:00")
    db.add_segment(m1["id"], "Вы", "mic", 0, 100, "Kubernetes кластер")
    db.add_segment(m1["id"], "Вы", "mic", 100, 200, "Kubernetes деплой")
    db.add_segment(m2["id"], "Вы", "mic", 0, 100, "Kubernetes и Docker")

    results = db.search_segments("Kubernetes", limit=2)
    assert len(results) == 2
    assert all("Kubernetes" in r["raw_text"] for r in results)
    assert db.search_segments("Kubernetes", limit=0) == []
    assert len(db.search_segments("Kubernetes", limit=20)) == 3


def test_search_multiple_terms_require_all_tokens(db: Database, meeting: dict) -> None:
    db.add_segment(meeting["id"], "Вы", "mic", 0, 100, "Kubernetes cluster setup")
    db.add_segment(meeting["id"], "Вы", "mic", 100, 200, "Docker compose setup")
    results = db.search_segments("Kubernetes setup")
    assert len(results) == 1
    assert "Kubernetes" in results[0]["raw_text"]
