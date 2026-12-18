"""Tests for app.exporter."""

from __future__ import annotations

import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.exporter import export_meeting_markdown  # noqa: E402


@pytest.fixture()
def meeting() -> dict:
    return {
        "id": "m-1",
        "title": "Планирование спринта",
        "started_at": "2026-12-17T10:00:00+00:00",
        "ended_at": "2026-12-17T10:45:00+00:00",
        "duration_sec": 2700,
        "app_source": "zoom",
    }


@pytest.fixture()
def segments() -> list[dict]:
    return [
        {
            "id": 1,
            "speaker": "Вы",
            "start_ms": 5000,
            "end_ms": 7000,
            "raw_text": "эээ ну",
            "clean_text": "Итак",
        },
        {
            "id": 2,
            "speaker": "Собеседник",
            "start_ms": 3_612_500,
            "end_ms": 3_614_000,
            "raw_text": "Давайте обсудим релиз",
            "clean_text": "",
        },
    ]


@pytest.fixture()
def ai_notes() -> dict:
    return {
        "summary": "Обсудили миграцию и релиз.",
        "decisions": ["Переходим на PostgreSQL", "Релиз в пятницу"],
        "action_items": [
            {"owner": "Вы", "task": "Подготовить миграцию", "deadline": "2026-12-20"},
            {"owner": "Неизвестно", "task": "Уточнить сроки", "deadline": None},
        ],
    }


def export(meeting_dict, segs, notes, tmp_path: Path) -> str:
    return export_meeting_markdown(meeting_dict, segs, notes, tmp_path).read_text(
        encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Path / filename
# ---------------------------------------------------------------------------


def test_file_created_at_expected_path_with_parents(
    meeting, segments, ai_notes, tmp_path: Path
) -> None:
    nested = tmp_path / "obsidian" / "calls"
    out = export_meeting_markdown(meeting, segments, ai_notes, nested)
    assert out == nested / "2026-12-17_Планирование спринта.md"
    assert out.is_file()
    assert nested.is_dir()


def test_hostile_title_sanitized_in_filename(tmp_path: Path) -> None:
    hostile = {"id": "m", "title": 'Отчёт: qa/релиз*?<>"|', "started_at": "2026-12-17T10:00:00"}
    out = export_meeting_markdown(hostile, [], None, tmp_path)
    assert out.name == "2026-12-17_Отчёт qa релиз.md"
    for char in '\\/:*?"<>|':
        assert char not in out.name


def test_long_title_truncated_to_80_chars(tmp_path: Path) -> None:
    meeting_dict = {"id": "m", "title": "x" * 120, "started_at": "2026-12-17T10:00:00"}
    out = export_meeting_markdown(meeting_dict, [], None, tmp_path)
    assert out.name == f"2026-12-17_{'x' * 80}.md"


def test_missing_started_at_falls_back_to_today(tmp_path: Path) -> None:
    meeting_dict = {"id": "m", "title": "Без даты"}
    out = export_meeting_markdown(meeting_dict, [], None, tmp_path)
    assert out.name.startswith(f"{date.today().isoformat()}_")


def test_unusable_title_falls_back_to_meeting(tmp_path: Path) -> None:
    meeting_dict = {"id": "m", "title": "///", "started_at": "2026-12-17T10:00:00"}
    out = export_meeting_markdown(meeting_dict, [], None, tmp_path)
    assert out.name == "2026-12-17_meeting.md"


# ---------------------------------------------------------------------------
# Frontmatter
# ---------------------------------------------------------------------------


def test_frontmatter_fields(meeting, segments, ai_notes, tmp_path: Path) -> None:
    content = export(meeting, segments, ai_notes, tmp_path)
    lines = content.splitlines()
    assert lines[0] == "---"
    closing = lines.index("---", 1)
    front = lines[1:closing]
    assert 'title: "Планирование спринта"' in front
    assert "date: 2026-12-17" in front
    assert 'duration: "45:00"' in front  # 2700 sec
    assert 'app_source: "zoom"' in front


def test_frontmatter_defaults_for_missing_keys(segments, tmp_path: Path) -> None:
    minimal = {"title": "Встреча", "started_at": "2026-12-17T10:00:00+00:00"}
    content = export(minimal, segments, None, tmp_path)
    assert 'duration: "00:00"' in content
    assert 'app_source: "manual"' in content


def test_duration_over_hour_renders_h_mm_ss(meeting, segments, tmp_path: Path) -> None:
    content = export({**meeting, "duration_sec": 3754}, segments, None, tmp_path)
    assert 'duration: "1:02:34"' in content


def test_frontmatter_title_quotes_escaped(tmp_path: Path) -> None:
    meeting_dict = {
        "id": "m",
        "title": 'Встреча "на выезде"',
        "started_at": "2026-12-17T10:00:00+00:00",
    }
    content = export(meeting_dict, [], None, tmp_path)
    assert 'title: "Встреча \\"на выезде\\""' in content


# ---------------------------------------------------------------------------
# Body sections
# ---------------------------------------------------------------------------


def test_summary_decisions_and_action_items_rendered(
    meeting, segments, ai_notes, tmp_path: Path
) -> None:
    content = export(meeting, segments, ai_notes, tmp_path)
    assert "# Планирование спринта" in content
    assert "## Summary" in content
    assert "Обсудили миграцию и релиз." in content
    assert "## Decisions" in content
    assert "- Переходим на PostgreSQL" in content
    assert "- Релиз в пятницу" in content
    assert "- [ ] Подготовить миграцию — @Вы (до 2026-12-20)" in content
    # owner "Неизвестно" is omitted
    assert "- [ ] Уточнить сроки" in content
    assert "@Неизвестно" not in content


def test_transcript_lines_use_mmss_from_start_ms(
    meeting, segments, tmp_path: Path
) -> None:
    content = export(meeting, segments, None, tmp_path)
    assert "## Transcript" in content
    assert "[00:05] **Вы**: Итак" in content
    # 3_612_500 ms -> floor 3612 s -> 1:00:12
    assert "[1:00:12] **Собеседник**: Давайте обсудим релиз" in content


def test_clean_text_preferred_over_raw_text(meeting, tmp_path: Path) -> None:
    segments = [
        {"id": 1, "speaker": "Вы", "start_ms": 1500, "raw_text": "грязный текст", "clean_text": "чистый текст"}
    ]
    content = export(meeting, segments, None, tmp_path)
    assert "[00:01] **Вы**: чистый текст" in content
    assert "грязный текст" not in content


def test_missing_speaker_defaults_and_raw_text_used(meeting, tmp_path: Path) -> None:
    segments = [{"id": 1, "start_ms": 0, "raw_text": "просто текст", "clean_text": None}]
    content = export(meeting, segments, None, tmp_path)
    assert "[00:00] **Собеседник**: просто текст" in content


def test_ai_notes_none_renders_placeholders(
    meeting, segments, tmp_path: Path
) -> None:
    content = export(meeting, segments, None, tmp_path)
    assert "_Саммари ещё не сгенерировано._" in content
    assert "_Решения не зафиксированы._" in content
    assert "_Задачи не зафиксированы._" in content


# ---------------------------------------------------------------------------
# DB-shaped ai_notes
# ---------------------------------------------------------------------------


def test_db_shaped_ai_notes_json_strings_parsed(
    meeting, segments, tmp_path: Path
) -> None:
    notes = {
        "summary": "Краткое саммари.",
        "decisions_json": '["Первое решение", "Второе решение"]',
        "action_items_json": json.dumps(
            [{"owner": "Вы", "task": "Задача", "deadline": "2026-12-25"}],
            ensure_ascii=False,
        ),
    }
    content = export(meeting, segments, notes, tmp_path)
    assert "Краткое саммари." in content
    assert "- Первое решение" in content
    assert "- Второе решение" in content
    assert "- [ ] Задача — @Вы (до 2026-12-25)" in content


def test_db_shaped_bad_json_treated_as_empty(meeting, segments, tmp_path: Path) -> None:
    notes = {"summary": "ок", "decisions_json": "{oops", "action_items_json": "не json"}
    content = export(meeting, segments, notes, tmp_path)
    assert "ок" in content
    assert "_Решения не зафиксированы._" in content
    assert "_Задачи не зафиксированы._" in content


# ---------------------------------------------------------------------------
# Robustness (review findings)
# ---------------------------------------------------------------------------


def test_same_meeting_reexport_overwrites(meeting, segments, ai_notes, tmp_path: Path) -> None:
    first = export_meeting_markdown(meeting, segments, ai_notes, tmp_path)
    second = export_meeting_markdown(meeting, segments, ai_notes, tmp_path)
    assert first == second
    assert first.is_file()


def test_two_meetings_same_day_same_title_get_distinct_files(tmp_path: Path) -> None:
    m1 = {"id": "a", "title": "Планёрка", "started_at": "2026-12-17T09:00:00"}
    m2 = {"id": "b", "title": "Планёрка", "started_at": "2026-12-17T11:00:00"}
    out1 = export_meeting_markdown(m1, [], None, tmp_path)
    out2 = export_meeting_markdown(m2, [], None, tmp_path)
    assert out1 != out2
    assert out1.is_file() and out2.is_file()
    assert out1.name == "2026-12-17_Планёрка.md"
    assert out2.name == "2026-12-17_Планёрка-2.md"


def test_sanitized_title_collision_gets_distinct_files(tmp_path: Path) -> None:
    m1 = {"id": "a", "title": "A/B", "started_at": "2026-12-17T09:00:00"}
    m2 = {"id": "b", "title": "A:B", "started_at": "2026-12-17T11:00:00"}
    out1 = export_meeting_markdown(m1, [], None, tmp_path)
    out2 = export_meeting_markdown(m2, [], None, tmp_path)
    assert out1 != out2


def test_frontmatter_is_valid_yaml(meeting, segments, ai_notes, tmp_path: Path) -> None:
    content = export(meeting, segments, ai_notes, tmp_path)
    front = content.split("---", 2)[1]
    data = yaml.safe_load(front)
    assert data["id"] == "m-1"
    assert data["title"] == "Планирование спринта"
    assert data["date"] == date(2026, 12, 17)
    assert data["duration"] == "45:00"
    assert data["app_source"] == "zoom"


def test_control_characters_stripped(meeting, tmp_path: Path) -> None:
    meeting_dict = {
        "id": "m",
        "title": "Встреча\x01 плохая\x07",
        "started_at": "2026-12-17T10:00:00",
    }
    out = export_meeting_markdown(meeting_dict, [], None, tmp_path)
    content = out.read_text(encoding="utf-8")
    assert "\x01" not in content and "\x07" not in content
    front = content.split("---", 2)[1]
    assert yaml.safe_load(front)["title"] == "Встреча плохая"


def test_emoji_title_filename_within_filesystem_byte_limit(tmp_path: Path) -> None:
    meeting_dict = {
        "id": "m",
        "title": "📣" * 100,
        "started_at": "2026-12-17T10:00:00",
    }
    out = export_meeting_markdown(meeting_dict, [], None, tmp_path)
    assert len(out.name.encode("utf-8")) <= 255
    assert out.is_file()


def test_decisions_string_does_not_render_per_character(meeting, segments, tmp_path: Path) -> None:
    notes = {"summary": "ок", "decisions": "сломано"}
    content = export(meeting, segments, notes, tmp_path)
    assert "_Решения не зафиксированы._" in content
    assert "- с" not in content


def test_ai_notes_string_does_not_crash(meeting, segments, tmp_path: Path) -> None:
    content = export(meeting, segments, "не словарь", tmp_path)
    assert "_Саммари ещё не сгенерировано._" in content


def test_none_and_junk_segments_are_skipped(meeting, tmp_path: Path) -> None:
    junk_segments = [
        None,
        {"id": 1, "start_ms": 0, "raw_text": ""},
        42,
        {"id": 2, "start_ms": 1000, "raw_text": "живая реплика"},
    ]
    content = export(meeting, junk_segments, None, tmp_path)  # type: ignore[arg-type]
    assert "живая реплика" in content
    assert content.count("**Вы**") + content.count("**Собеседник**") == 1


def test_none_segments_renders_empty_transcript(meeting, tmp_path: Path) -> None:
    content = export(meeting, None, None, tmp_path)  # type: ignore[arg-type]
    assert "## Transcript" in content


def test_epoch_started_at_yields_correct_date(tmp_path: Path) -> None:
    ts = int(datetime(2026, 12, 17, 10, 0, tzinfo=timezone.utc).timestamp())
    out = export_meeting_markdown(
        {"id": "m", "title": "Эпоха", "started_at": ts}, [], None, tmp_path
    )
    assert out.name.startswith("2026-12-17_")


def test_datetime_started_at_yields_correct_date(tmp_path: Path) -> None:
    out = export_meeting_markdown(
        {
            "id": "m",
            "title": "ДатаВремя",
            "started_at": datetime(2026, 12, 17, 10, 0),
        },
        [],
        None,
        tmp_path,
    )
    assert out.name.startswith("2026-12-17_")


def test_infinite_duration_does_not_crash(meeting, segments, tmp_path: Path) -> None:
    content = export({**meeting, "duration_sec": float("inf")}, segments, None, tmp_path)
    assert 'duration: "00:00"' in content


def test_id_in_frontmatter(meeting, segments, ai_notes, tmp_path: Path) -> None:
    content = export(meeting, segments, ai_notes, tmp_path)
    front = content.split("---", 2)[1]
    assert yaml.safe_load(front)["id"] == "m-1"


def test_lone_surrogate_in_title_does_not_crash(meeting, tmp_path: Path) -> None:
    meeting_dict = {
        "id": "m",
        "title": "Встреча \ud800 с суррогатом",
        "started_at": "2026-12-17T10:00:00",
    }
    out = export_meeting_markdown(meeting_dict, [], None, tmp_path)
    content = out.read_text(encoding="utf-8")
    assert "с суррогатом" in content
    assert "\ud800" not in content


def test_c1_control_characters_stripped(meeting, tmp_path: Path) -> None:
    meeting_dict = {
        "id": "m",
        "title": "Встреча\x9f с C1",
        "started_at": "2026-12-17T10:00:00",
    }
    out = export_meeting_markdown(meeting_dict, [], None, tmp_path)
    front = out.read_text(encoding="utf-8").split("---", 2)[1]
    data = yaml.safe_load(front)  # would raise on C1 controls
    assert data["title"] == "Встреча с C1"


def test_no_tmp_files_left_behind(meeting, segments, ai_notes, tmp_path: Path) -> None:
    export_meeting_markdown(meeting, segments, ai_notes, tmp_path)
    assert list(tmp_path.glob("*.tmp")) == []


def test_reexport_same_meeting_with_quotes_in_id_overwrites(
    tmp_path: Path,
) -> None:
    meeting_dict = {
        "id": 'a"b\\c',
        "title": "Кавычки в id",
        "started_at": "2026-12-17T10:00:00",
    }
    first = export_meeting_markdown(meeting_dict, [], None, tmp_path)
    second = export_meeting_markdown(meeting_dict, [], None, tmp_path)
    assert first == second


def test_exported_file_is_world_readable(meeting, segments, tmp_path: Path) -> None:
    out = export_meeting_markdown(meeting, segments, None, tmp_path)
    assert out.stat().st_mode & 0o044 == 0o044
