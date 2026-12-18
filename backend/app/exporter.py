"""Obsidian-ready Markdown export for CallScribe meetings."""

from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path

_FILENAME_TITLE_MAX_BYTES = 200  # UTF-8 budget (filesystem limit is 255)
_FILENAME_TITLE_MAX_CHARS = 80
_DEFAULT_FILENAME_TITLE = "meeting"
_HOSTILE_FILENAME_CHARS = '\\/:*?"<>|#^[]'
# C0 + C1 control characters: forbidden in YAML double-quoted scalars
# and in filenames.
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\x80-\x9f]")
_WHITESPACE_RE = re.compile(r"\s+")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_DEFAULT_SPEAKER = "Собеседник"


def _clean_text(value: object) -> str:
    """Sanitize to a single safe line.

    Fixes lone UTF-8 surrogates (would break ``write_text``), strips C0
    control characters (would break YAML and filenames), collapses all
    whitespace (incl. newlines) and trims.
    """
    if value is None:
        return ""
    text = str(value)
    text = text.encode("utf-8", "replace").decode("utf-8")
    text = _CONTROL_CHARS_RE.sub("", text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def _sanitize_filename_title(title: object) -> str:
    """Filesystem-safe title: hostile chars -> space, collapse, truncate."""
    text = _clean_text(title)
    for char in _HOSTILE_FILENAME_CHARS:
        text = text.replace(char, " ")
    text = _WHITESPACE_RE.sub(" ", text).strip()
    if len(text) > _FILENAME_TITLE_MAX_CHARS:
        text = text[:_FILENAME_TITLE_MAX_CHARS].rstrip()
    # Cap the UTF-8 byte length (APFS/ext4 limit is 255 bytes per component;
    # emoji/CJK titles otherwise raise OSError at write time).
    while len(text.encode("utf-8")) > _FILENAME_TITLE_MAX_BYTES:
        text = text[:-1].rstrip()
    return text or _DEFAULT_FILENAME_TITLE


def _yaml_quote(value: object) -> str:
    """Double-quoted YAML scalar with inner quotes/backslashes escaped."""
    escaped = _clean_text(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _meeting_date(meeting: dict) -> date:
    """Date of the meeting from started_at, tolerant to odd formats."""
    raw = meeting.get("started_at")
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        try:
            return datetime.fromtimestamp(raw, tz=timezone.utc).date()
        except (OSError, OverflowError, ValueError):
            return date.today()
    if isinstance(raw, str) and raw.strip():
        text = raw.strip()
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
        except ValueError:
            match = _ISO_DATE_RE.search(text)
            if match:
                try:
                    return date.fromisoformat(match.group(0))
                except ValueError:
                    pass
    return date.today()


def _format_seconds(total_seconds: int) -> str:
    """Seconds -> 'MM:SS' or 'H:MM:SS'."""
    hours, remainder = divmod(max(total_seconds, 0), 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def _format_duration_sec(value: object) -> str:
    try:
        return _format_seconds(int(value))  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return "00:00"


def _format_start_ms(value: object) -> str:
    try:
        return _format_seconds(int(value) // 1000)  # floor to seconds
    except (TypeError, ValueError, OverflowError):
        return "00:00"


def _parse_json_list(raw: object) -> list:
    """Parse a JSON string that must be a list; bad input -> empty."""
    if isinstance(raw, list):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return []
    return parsed if isinstance(parsed, list) else []


def _normalize_ai_notes(ai_notes: object) -> dict:
    """Accept both app-shaped (decisions) and DB-shaped (decisions_json) dicts."""
    if not isinstance(ai_notes, dict):
        return {}
    notes = dict(ai_notes)
    if not isinstance(notes.get("decisions"), list):
        notes["decisions"] = _parse_json_list(notes.get("decisions_json"))
    if not isinstance(notes.get("action_items"), list):
        notes["action_items"] = _parse_json_list(notes.get("action_items_json"))
    if not isinstance(notes.get("entities"), dict):
        raw_ent = notes.get("entities_json")
        if isinstance(raw_ent, str) and raw_ent.strip():
            try:
                parsed = json.loads(raw_ent)
                notes["entities"] = parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                notes["entities"] = {}
        else:
            notes["entities"] = {}
    return notes


def _format_action_item(item: dict) -> str | None:
    """'- [ ] task — @owner (до deadline)'; owner omitted when unknown."""
    task = _clean_text(item.get("task"))
    if not task:
        return None
    owner = _clean_text(item.get("owner"))
    deadline = _clean_text(item.get("deadline"))
    line = f"- [ ] {task}"
    if owner and owner != "Неизвестно":
        line += f" — @{owner}"
    if deadline:
        line += f" (до {deadline})"
    return line


def _format_transcript_line(segment: dict) -> str | None:
    timestamp = _format_start_ms(segment.get("start_ms"))
    speaker = _clean_text(segment.get("speaker")) or _DEFAULT_SPEAKER
    text = _clean_text(segment.get("clean_text")) or _clean_text(
        segment.get("raw_text")
    )
    if not text:
        return None
    return f"[{timestamp}] **{speaker}**: {text}"


def _existing_meeting_id(path: Path) -> str | None:
    """Meeting id from an exported file's frontmatter, or None."""
    try:
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    for line in content.splitlines():
        if line.startswith("id: "):
            raw = line[len("id: "):].strip()
            if raw.startswith('"') and raw.endswith('"') and len(raw) >= 2:
                raw = raw[1:-1].replace('\\"', '"').replace("\\\\", "\\")
            return raw
    return None


def _publish_atomically(tmp_name: str, output_dir: Path, base: str,
                        meeting_id: str) -> Path:
    """Claim a non-colliding path and move the temp file onto it.

    ``os.link`` fails atomically when the target exists, so two parallel
    exports of *different* meetings with the same date+title can never
    silently overwrite each other: the loser re-resolves to the next free
    suffix. Re-export of the same meeting (matched by id in frontmatter)
    overwrites via ``os.replace``.
    """
    path = output_dir / f"{base}.md"
    suffix = 1
    while True:
        if path.exists():
            if meeting_id and _existing_meeting_id(path) == meeting_id:
                os.replace(tmp_name, path)  # re-export of the same meeting
                return path
        else:
            try:
                os.link(tmp_name, path)  # atomic claim
            except FileExistsError:
                pass  # someone claimed it meanwhile; take the next suffix
            else:
                os.unlink(tmp_name)
                return path
        suffix += 1
        path = output_dir / f"{base}-{suffix}.md"


def export_meeting_markdown(
    meeting: dict,
    segments: list[dict],
    ai_notes: dict | None,
    output_dir: Path,
) -> Path:
    """Write the meeting as Obsidian-ready Markdown and return its Path."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    meeting = meeting if isinstance(meeting, dict) else {}
    title = _clean_text(meeting.get("title")) or "Без названия"
    meeting_id = _clean_text(meeting.get("id"))
    day = _meeting_date(meeting)
    base = f"{day.isoformat()}_{_sanitize_filename_title(meeting.get('title'))}"

    notes = _normalize_ai_notes(ai_notes)
    summary = _clean_text(notes.get("summary"))
    decisions = [
        _clean_text(item)
        for item in (notes.get("decisions") or [])
        if isinstance(item, (str, int, float))
    ]
    decisions = [item for item in decisions if item]
    action_items = [
        item for item in (notes.get("action_items") or []) if isinstance(item, dict)
    ]

    duration = _format_duration_sec(meeting.get("duration_sec"))
    app_source = _clean_text(meeting.get("app_source")) or "manual"

    lines: list[str] = [
        "---",
        f"id: {_yaml_quote(meeting_id)}",
        f"title: {_yaml_quote(title)}",
        f"date: {day.isoformat()}",
        f"duration: {_yaml_quote(duration)}",
        f"app_source: {_yaml_quote(app_source)}",
        "---",
        "",
        f"# {title}",
        "",
        "## Summary",
        "",
        summary if summary else "_Саммари ещё не сгенерировано._",
        "",
        "## Decisions",
        "",
    ]
    if decisions:
        lines.extend(f"- {item}" for item in decisions)
    else:
        lines.append("_Решения не зафиксированы._")

    lines += ["", "## Action Items", ""]
    rendered_items = [line for item in action_items if (line := _format_action_item(item))]
    if rendered_items:
        lines.extend(rendered_items)
    else:
        lines.append("_Задачи не зафиксированы._")

    entities = notes.get("entities") if isinstance(notes.get("entities"), dict) else {}
    entity_sections = [
        ("Сроки", entities.get("deadlines")),
        ("Бюджеты и цифры", entities.get("budgets")),
        ("Люди", entities.get("people")),
        ("Сервисы и ссылки", entities.get("links_services")),
    ]
    non_empty_entities = [
        (label, vals)
        for label, vals in entity_sections
        if isinstance(vals, list) and any(str(v).strip() for v in vals)
    ]
    if non_empty_entities:
        lines += ["", "## Entities & Numbers", ""]
        for label, vals in non_empty_entities:
            joined = ", ".join(str(v).strip() for v in vals if str(v).strip())
            lines.append(f"- **{label}**: {joined}")

    lines += ["", "## Transcript", ""]
    for segment in segments or []:
        if not isinstance(segment, dict):
            continue
        line = _format_transcript_line(segment)
        if line:
            lines.append(line)

    content = "\n".join(lines)
    if not content.endswith("\n"):
        content += "\n"

    # Atomic write: never leave a torn file on crash, never clobber a
    # concurrent export of a different meeting, and keep readable
    # permissions (mkstemp creates the temp file as 0600).
    fd, tmp_name = tempfile.mkstemp(
        dir=output_dir, prefix=f".{base}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
            tmp_file.write(content)
        os.chmod(tmp_name, 0o644)
        return _publish_atomically(tmp_name, output_dir, base, meeting_id)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
