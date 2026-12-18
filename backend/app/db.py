"""SQLite + FTS5 storage layer for CallScribe."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meetings (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    duration_sec INTEGER DEFAULT 0,
    app_source TEXT,
    audio_path TEXT,
    markdown_path TEXT,
    status TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS segments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    speaker TEXT NOT NULL,
    channel TEXT NOT NULL,
    start_ms INTEGER NOT NULL,
    end_ms INTEGER NOT NULL,
    raw_text TEXT NOT NULL,
    clean_text TEXT,
    language TEXT
);

CREATE TABLE IF NOT EXISTS ai_notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    summary TEXT,
    decisions_json TEXT,
    action_items_json TEXT,
    model_used TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chat_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    meeting_id TEXT REFERENCES meetings(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS segments_fts USING fts5(
    meeting_id UNINDEXED,
    speaker,
    content,
    tokenize = 'unicode61'
);

CREATE INDEX IF NOT EXISTS idx_segments_meeting_id
    ON segments(meeting_id);
CREATE INDEX IF NOT EXISTS idx_segments_meeting_start
    ON segments(meeting_id, start_ms);
CREATE INDEX IF NOT EXISTS idx_ai_notes_meeting_id
    ON ai_notes(meeting_id);
CREATE INDEX IF NOT EXISTS idx_chat_messages_meeting_id
    ON chat_messages(meeting_id);

CREATE TABLE IF NOT EXISTS action_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    owner TEXT,
    task TEXT NOT NULL,
    deadline TEXT,
    is_done INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_action_items_meeting_id
    ON action_items(meeting_id);

CREATE TABLE IF NOT EXISTS segment_embeddings (
    segment_id INTEGER PRIMARY KEY REFERENCES segments(id) ON DELETE CASCADE,
    meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    vector_json TEXT NOT NULL,
    model TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_segment_embeddings_meeting_id
    ON segment_embeddings(meeting_id);

CREATE TRIGGER IF NOT EXISTS segments_fts_delete
AFTER DELETE ON segments
BEGIN
    DELETE FROM segments_fts WHERE rowid = old.id;
END;

CREATE TRIGGER IF NOT EXISTS segments_fts_update
AFTER UPDATE OF speaker, raw_text, clean_text ON segments
BEGIN
    DELETE FROM segments_fts WHERE rowid = old.id;
    INSERT INTO segments_fts (rowid, meeting_id, speaker, content)
    VALUES (
        new.id,
        new.meeting_id,
        new.speaker,
        CASE
            WHEN new.clean_text IS NOT NULL AND new.clean_text != new.raw_text
                THEN new.raw_text || ' ' || new.clean_text
            ELSE new.raw_text
        END
    );
END;
"""

_MEETING_COLUMNS = (
    "id",
    "title",
    "started_at",
    "ended_at",
    "duration_sec",
    "app_source",
    "audio_path",
    "markdown_path",
    "status",
)

_UPDATABLE_MEETING_FIELDS = frozenset(_MEETING_COLUMNS) - {"id"}

_FTS_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    return {key: row[key] for key in row.keys()}


def _rows_to_dicts(rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
    return [{key: row[key] for key in row.keys()} for row in rows]


def _json_or_none(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        try:
            json.loads(value)
        except (ValueError, TypeError):
            return json.dumps(value, ensure_ascii=False)
        return value
    return json.dumps(value, ensure_ascii=False)


MAX_LIMIT = 1000


class Database:
    """SQLite database manager with FTS5 full-text search.

    Every operation uses its own connection (or the shared in-memory
    connection for ``:memory:``) wrapped in a transaction context manager,
    with ``PRAGMA foreign_keys=ON`` and WAL journaling enabled.
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        self._uri = self.db_path.startswith("file:")
        self._is_memory = self.db_path == ":memory:" or (
            self._uri
            and (
                "mode=memory" in self.db_path
                or self.db_path.startswith("file::memory:")
            )
        )
        self._memory_conn: sqlite3.Connection | None = None
        self._lock = threading.RLock()
        self._closed = False
        if self._is_memory:
            self._memory_conn = self._connect_raw()
        elif not self._uri:
            path = Path(self.db_path).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            self.db_path = str(path)

    def _connect_raw(self) -> sqlite3.Connection:
        if self._is_memory and self._memory_conn is not None:
            return self._memory_conn
        conn = sqlite3.connect(
            self.db_path,
            timeout=30.0,
            uri=self._uri,
            check_same_thread=not self._is_memory,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        if not self._is_memory:
            conn.execute("PRAGMA journal_mode = WAL")
        if self._is_memory:
            self._memory_conn = conn
        return conn

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a transactional connection; commit on success, rollback on error."""
        if self._closed:
            raise RuntimeError("Database is closed")
        if self._is_memory:
            with self._lock:
                if self._closed:
                    raise RuntimeError("Database is closed")
                conn = self._connect_raw()
                try:
                    conn.execute("PRAGMA foreign_keys = ON")
                    yield conn
                    conn.commit()
                except BaseException:
                    conn.rollback()
                    raise
            return

        conn = self._connect_raw()
        try:
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    def close(self) -> None:
        """Close the database; any later use raises RuntimeError."""
        self._closed = True
        if self._memory_conn is not None:
            self._memory_conn.close()
            self._memory_conn = None

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------
    def init_db(self) -> None:
        """Create tables, indexes, triggers and FTS5 virtual table."""
        with self.connect() as conn:
            try:
                conn.executescript("BEGIN;\n" + SCHEMA_SQL + "\nCOMMIT;")
            except BaseException:
                if conn.in_transaction:
                    conn.rollback()
                raise
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(ai_notes)").fetchall()
            }
            if "entities_json" not in cols:
                conn.execute("ALTER TABLE ai_notes ADD COLUMN entities_json TEXT")

    # ------------------------------------------------------------------
    # Meetings
    # ------------------------------------------------------------------
    def create_meeting(
        self,
        title: str,
        started_at: str | None = None,
        app_source: str | None = None,
        status: str = "recording",
        *,
        meeting_id: str | None = None,
        ended_at: str | None = None,
        duration_sec: int = 0,
        audio_path: str | None = None,
        markdown_path: str | None = None,
    ) -> dict[str, Any]:
        meeting_id = meeting_id or str(uuid.uuid4())
        started_at = started_at or _utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO meetings (
                    id, title, started_at, ended_at, duration_sec,
                    app_source, audio_path, markdown_path, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    meeting_id,
                    title,
                    started_at,
                    ended_at,
                    duration_sec,
                    app_source,
                    audio_path,
                    markdown_path,
                    status,
                ),
            )
            row = conn.execute(
                "SELECT * FROM meetings WHERE id = ?", (meeting_id,)
            ).fetchone()
        result = _row_to_dict(row)
        if result is None:  # pragma: no cover - defensive
            raise RuntimeError("Failed to create meeting")
        return result

    def get_meeting(self, meeting_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM meetings WHERE id = ?", (meeting_id,)
            ).fetchone()
        return _row_to_dict(row)

    def list_meetings(
        self,
        limit: int = 100,
        offset: int = 0,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM meetings"
        params: list[Any] = []
        if status is not None:
            query += " WHERE status = ?"
            params.append(status)
        if limit <= 0:
            return []
        limit = min(limit, MAX_LIMIT)
        offset = max(offset, 0)
        query += (
            " ORDER BY COALESCE(julianday(started_at), 0) DESC, started_at DESC, id DESC"
            " LIMIT ? OFFSET ?"
        )
        params.extend([limit, offset])
        with self.connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return _rows_to_dicts(rows)

    def update_meeting(self, meeting_id: str, **fields: Any) -> dict[str, Any] | None:
        if not fields:
            return self.get_meeting(meeting_id)
        unknown = set(fields) - _UPDATABLE_MEETING_FIELDS
        if unknown:
            raise ValueError(
                f"Unknown or non-updatable meeting fields: {sorted(unknown)}"
            )
        assignments = ", ".join(f"{name} = ?" for name in fields)
        params = list(fields.values()) + [meeting_id]
        with self.connect() as conn:
            conn.execute(
                f"UPDATE meetings SET {assignments} WHERE id = ?", params
            )
        return self.get_meeting(meeting_id)

    def delete_meeting(self, meeting_id: str) -> bool:
        with self.connect() as conn:
            cursor = conn.execute(
                "DELETE FROM meetings WHERE id = ?", (meeting_id,)
            )
        return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Segments
    # ------------------------------------------------------------------
    def add_segment(
        self,
        meeting_id: str,
        speaker: str,
        channel: str,
        start_ms: int,
        end_ms: int,
        raw_text: str,
        clean_text: str | None = None,
        language: str | None = None,
    ) -> dict[str, Any]:
        with self.connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO segments (
                    meeting_id, speaker, channel, start_ms, end_ms,
                    raw_text, clean_text, language
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    meeting_id,
                    speaker,
                    channel,
                    start_ms,
                    end_ms,
                    raw_text,
                    clean_text,
                    language,
                ),
            )
            segment_id = cursor.lastrowid
            content = raw_text
            if clean_text and clean_text != raw_text:
                content = f"{raw_text} {clean_text}"
            conn.execute(
                """
                INSERT INTO segments_fts (rowid, meeting_id, speaker, content)
                VALUES (?, ?, ?, ?)
                """,
                (segment_id, meeting_id, speaker, content),
            )
            row = conn.execute(
                "SELECT * FROM segments WHERE id = ?", (segment_id,)
            ).fetchone()
        result = _row_to_dict(row)
        if result is None:  # pragma: no cover - defensive
            raise RuntimeError("Failed to read inserted row")
        return result

    def get_segments(self, meeting_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM segments
                WHERE meeting_id = ?
                ORDER BY start_ms ASC, id ASC
                """,
                (meeting_id,),
            ).fetchall()
        return _rows_to_dicts(rows)

    def replace_meeting_segments(
        self, meeting_id: str, segments: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Atomically replace all segments of a meeting (triggers keep FTS5 in sync)."""
        with self.connect() as conn:
            conn.execute("DELETE FROM segments WHERE meeting_id = ?", (meeting_id,))
            for seg in segments:
                conn.execute(
                    """
                    INSERT INTO segments (
                        meeting_id, speaker, channel, start_ms, end_ms,
                        raw_text, clean_text, language
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        meeting_id,
                        seg["speaker"],
                        seg["channel"],
                        int(seg["start_ms"]),
                        int(seg["end_ms"]),
                        seg["raw_text"],
                        seg.get("clean_text"),
                        seg.get("language"),
                    ),
                )
        return self.get_segments(meeting_id)

    def get_segment(self, segment_id: int) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM segments WHERE id = ?", (segment_id,)
            ).fetchone()
        return _row_to_dict(row)

    def set_segment_clean_text(
        self, segment_id: int, clean_text: str | None
    ) -> dict[str, Any] | None:
        """Update the LLM-cleaned text of a segment (keeps FTS in sync)."""
        with self.connect() as conn:
            conn.execute(
                "UPDATE segments SET clean_text = ? WHERE id = ?",
                (clean_text, segment_id),
            )
            row = conn.execute(
                "SELECT * FROM segments WHERE id = ?", (segment_id,)
            ).fetchone()
        return _row_to_dict(row)

    def update_segment(
        self,
        segment_id: int,
        *,
        clean_text: str | None = None,
        speaker: str | None = None,
    ) -> dict[str, Any] | None:
        """Update segment text and/or speaker (keeps FTS5 in sync via trigger)."""
        assignments: list[str] = []
        params: list[Any] = []
        if clean_text is not None:
            assignments.append("clean_text = ?")
            params.append(clean_text)
        if speaker is not None:
            assignments.append("speaker = ?")
            params.append(speaker)
        if not assignments:
            return self.get_segment(segment_id)
        params.append(segment_id)
        with self.connect() as conn:
            conn.execute(
                f"UPDATE segments SET {', '.join(assignments)} WHERE id = ?",
                params,
            )
            row = conn.execute(
                "SELECT * FROM segments WHERE id = ?", (segment_id,)
            ).fetchone()
        return _row_to_dict(row)

    def rename_speaker(
        self, meeting_id: str, old_speaker: str, new_speaker: str
    ) -> int:
        """Rename all occurrences of a speaker in a meeting (keeps FTS5 in sync)."""
        with self.connect() as conn:
            cursor = conn.execute(
                """
                UPDATE segments
                SET speaker = ?
                WHERE meeting_id = ? AND speaker = ?
                """,
                (new_speaker, meeting_id, old_speaker),
            )
        return int(cursor.rowcount)

    @staticmethod
    def _build_fts_query(query: str) -> str:
        """Turn arbitrary user text into a safe FTS5 MATCH query.

        Every token is extracted with a Unicode-aware pattern (so punctuation
        and FTS operators such as ``* ( ) : ^ - " OR AND NOT NEAR`` cannot be
        interpreted as syntax), quoted, and turned into a prefix query.
        """
        tokens = [
            token
            for token in _FTS_TOKEN_RE.findall(query or "")
            if any(ch.isalnum() for ch in token)
        ]
        if not tokens:
            return ""
        parts = []
        for token in tokens:
            escaped = token.replace('"', '""')
            parts.append(f'"{escaped}"*')
        return " AND ".join(parts)

    def search_segments(
        self,
        query: str,
        limit: int = 20,
        *,
        meeting_id: str | None = None,
    ) -> list[dict[str, Any]]:
        match_query = self._build_fts_query(query)
        if not match_query or limit <= 0:
            return []
        limit = min(limit, MAX_LIMIT)
        where = "segments_fts MATCH ?"
        params: list[Any] = [match_query]
        if meeting_id is not None:
            where += " AND s.meeting_id = ?"
            params.append(meeting_id)
        params.append(limit)
        with self.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT
                    s.id,
                    s.meeting_id,
                    s.speaker,
                    s.channel,
                    s.start_ms,
                    s.end_ms,
                    s.raw_text,
                    s.clean_text,
                    s.language,
                    m.title AS meeting_title,
                    m.started_at AS meeting_started_at,
                    snippet(segments_fts, 2, '[', ']', '…', 12) AS snippet,
                    bm25(segments_fts) AS rank
                FROM segments_fts
                JOIN segments s ON s.id = segments_fts.rowid
                JOIN meetings m ON m.id = s.meeting_id
                WHERE {where}
                ORDER BY bm25(segments_fts), s.start_ms ASC, s.id ASC
                LIMIT ?
                """,
                params,
            ).fetchall()
        return _rows_to_dicts(rows)

    # ------------------------------------------------------------------
    # AI notes
    # ------------------------------------------------------------------
    def save_ai_notes(
        self,
        meeting_id: str,
        summary: str | None = None,
        decisions: Any = None,
        action_items: Any = None,
        model_used: str | None = None,
        *,
        decisions_json: Any = None,
        action_items_json: Any = None,
        entities: Any = None,
        entities_json: Any = None,
        created_at: str | None = None,
    ) -> dict[str, Any]:
        if decisions is None:
            decisions = decisions_json
        if action_items is None:
            action_items = action_items_json
        if entities is None:
            entities = entities_json
        created_at = created_at or _utc_now_iso()
        with self.connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO ai_notes (
                    meeting_id, summary, decisions_json, action_items_json,
                    entities_json, model_used, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    meeting_id,
                    summary,
                    _json_or_none(decisions),
                    _json_or_none(action_items),
                    _json_or_none(entities),
                    model_used,
                    created_at,
                ),
            )
            note_id = cursor.lastrowid
            row = conn.execute(
                "SELECT * FROM ai_notes WHERE id = ?", (note_id,)
            ).fetchone()
            self._sync_action_items_conn(conn, meeting_id, action_items, created_at)
        result = _row_to_dict(row)
        if result is None:  # pragma: no cover - defensive
            raise RuntimeError("Failed to read inserted row")
        return result

    @staticmethod
    def _sync_action_items_conn(
        conn: sqlite3.Connection,
        meeting_id: str,
        action_items: Any,
        created_at: str,
    ) -> None:
        if isinstance(action_items, str):
            try:
                parsed = json.loads(action_items)
            except json.JSONDecodeError:
                parsed = []
        elif isinstance(action_items, list):
            parsed = action_items
        else:
            parsed = []

        conn.execute("DELETE FROM action_items WHERE meeting_id = ?", (meeting_id,))
        for item in parsed:
            if not isinstance(item, dict):
                continue
            task_text = str(item.get("task") or item.get("text") or "").strip()
            if not task_text:
                continue
            owner = item.get("owner")
            deadline = item.get("deadline")
            conn.execute(
                """
                INSERT INTO action_items (meeting_id, owner, task, deadline, is_done, created_at)
                VALUES (?, ?, ?, ?, 0, ?)
                """,
                (
                    meeting_id,
                    str(owner).strip() if owner else None,
                    task_text,
                    str(deadline).strip() if deadline else None,
                    created_at,
                ),
            )

    def list_action_items(
        self,
        *,
        only_open: bool = False,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        limit = min(limit, MAX_LIMIT)
        where = "WHERE ai.is_done = 0" if only_open else ""
        with self.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT
                    ai.id,
                    ai.meeting_id,
                    ai.owner,
                    ai.task,
                    ai.deadline,
                    ai.is_done,
                    ai.created_at,
                    m.title AS meeting_title,
                    m.started_at AS meeting_started_at
                FROM action_items ai
                JOIN meetings m ON m.id = ai.meeting_id
                {where}
                ORDER BY ai.is_done ASC, COALESCE(julianday(ai.created_at), 0) DESC, ai.id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        items = _rows_to_dicts(rows)
        for item in items:
            item["is_done"] = bool(item.get("is_done"))
        return items

    def update_action_item(
        self, item_id: int, *, is_done: bool
    ) -> dict[str, Any] | None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE action_items SET is_done = ? WHERE id = ?",
                (1 if is_done else 0, item_id),
            )
            row = conn.execute(
                """
                SELECT
                    ai.id,
                    ai.meeting_id,
                    ai.owner,
                    ai.task,
                    ai.deadline,
                    ai.is_done,
                    ai.created_at,
                    m.title AS meeting_title,
                    m.started_at AS meeting_started_at
                FROM action_items ai
                JOIN meetings m ON m.id = ai.meeting_id
                WHERE ai.id = ?
                """,
                (item_id,),
            ).fetchone()
        item = _row_to_dict(row)
        if item is not None:
            item["is_done"] = bool(item.get("is_done"))
        return item

    # ------------------------------------------------------------------
    # Embeddings & Hybrid Search
    # ------------------------------------------------------------------
    def upsert_segment_embedding(
        self,
        segment_id: int,
        meeting_id: str,
        vector: list[float],
        model: str | None = None,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO segment_embeddings (segment_id, meeting_id, vector_json, model, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(segment_id) DO UPDATE SET
                    vector_json = excluded.vector_json,
                    model = excluded.model,
                    created_at = excluded.created_at
                """,
                (segment_id, meeting_id, json.dumps(vector), model, _utc_now_iso()),
            )

    def vector_search_segments(
        self,
        query_vector: list[float],
        *,
        limit: int = 10,
        meeting_id: str | None = None,
        min_similarity: float = 0.25,
    ) -> list[dict[str, Any]]:
        if not query_vector or limit <= 0:
            return []
        q_norm = sum(v * v for v in query_vector) ** 0.5
        if q_norm == 0.0:
            return []

        where = "WHERE e.meeting_id = ?" if meeting_id is not None else ""
        params: tuple[Any, ...] = (meeting_id,) if meeting_id is not None else ()
        with self.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT
                    s.id,
                    s.meeting_id,
                    s.speaker,
                    s.channel,
                    s.start_ms,
                    s.end_ms,
                    s.raw_text,
                    s.clean_text,
                    s.language,
                    m.title AS meeting_title,
                    m.started_at AS meeting_started_at,
                    e.vector_json
                FROM segment_embeddings e
                JOIN segments s ON s.id = e.segment_id
                JOIN meetings m ON m.id = s.meeting_id
                {where}
                """,
                params,
            ).fetchall()

        scored: list[tuple[float, dict[str, Any]]] = []
        for row in rows:
            item = dict(row)
            raw_vec = item.pop("vector_json", "[]")
            try:
                vec = json.loads(raw_vec)
            except json.JSONDecodeError:
                continue
            if len(vec) != len(query_vector):
                continue
            dot = sum(a * b for a, b in zip(query_vector, vec))
            v_norm = sum(v * v for v in vec) ** 0.5
            if v_norm == 0.0:
                continue
            sim = dot / (q_norm * v_norm)
            if sim < min_similarity:
                continue
            text = (item.get("clean_text") or item.get("raw_text") or "").strip()
            item["snippet"] = text[:160]
            item["score"] = sim
            scored.append((sim, item))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in scored[:limit]]

    def hybrid_search_segments(
        self,
        query: str,
        *,
        query_vector: list[float] | None = None,
        limit: int = 10,
        meeting_id: str | None = None,
    ) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        fts_hits = self.search_segments(
            query, limit=max(limit * 2, 20), meeting_id=meeting_id
        )
        if not query_vector:
            return fts_hits[:limit]
        vec_hits = self.vector_search_segments(
            query_vector, limit=max(limit * 2, 20), meeting_id=meeting_id
        )
        if not vec_hits:
            return fts_hits[:limit]

        # Reciprocal Rank Fusion (RRF)
        rrf_k = 60.0
        scores: dict[int, float] = {}
        by_id: dict[int, dict[str, Any]] = {}
        for rank, hit in enumerate(fts_hits, start=1):
            seg_id = int(hit["id"])
            scores[seg_id] = scores.get(seg_id, 0.0) + 1.0 / (rrf_k + rank)
            by_id[seg_id] = hit
        for rank, hit in enumerate(vec_hits, start=1):
            seg_id = int(hit["id"])
            scores[seg_id] = scores.get(seg_id, 0.0) + 1.0 / (rrf_k + rank)
            if seg_id not in by_id:
                by_id[seg_id] = hit

        ranked_ids = sorted(scores, key=lambda sid: scores[sid], reverse=True)
        return [by_id[sid] for sid in ranked_ids[:limit]]

    # ------------------------------------------------------------------
    # Analytics & stats
    # ------------------------------------------------------------------
    def get_stats(self) -> dict[str, Any]:
        with self.connect() as conn:
            m_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_meetings,
                    COALESCE(SUM(duration_sec), 0) AS total_duration_sec
                FROM meetings
                WHERE status = 'ready'
                """
            ).fetchone()
            seg_rows = conn.execute(
                """
                SELECT
                    channel,
                    COALESCE(SUM(MAX(end_ms - start_ms, 0)), 0) AS total_ms
                FROM segments
                GROUP BY channel
                """
            ).fetchall()
            ai_row = conn.execute(
                """
                SELECT
                    SUM(CASE WHEN is_done = 0 THEN 1 ELSE 0 END) AS open_items,
                    SUM(CASE WHEN is_done = 1 THEN 1 ELSE 0 END) AS done_items
                FROM action_items
                """
            ).fetchone()

        mic_ms = 0
        sys_ms = 0
        for row in seg_rows:
            if row["channel"] == "mic":
                mic_ms = int(row["total_ms"] or 0)
            elif row["channel"] == "system":
                sys_ms = int(row["total_ms"] or 0)
        total_ms = mic_ms + sys_ms
        mic_pct = round((mic_ms / total_ms) * 100.0, 1) if total_ms > 0 else 0.0
        sys_pct = round((sys_ms / total_ms) * 100.0, 1) if total_ms > 0 else 0.0

        return {
            "total_meetings": int(m_row["total_meetings"] or 0) if m_row else 0,
            "total_duration_sec": int(m_row["total_duration_sec"] or 0) if m_row else 0,
            "open_action_items": int(ai_row["open_items"] or 0) if ai_row else 0,
            "done_action_items": int(ai_row["done_items"] or 0) if ai_row else 0,
            "mic_duration_ms": mic_ms,
            "system_duration_ms": sys_ms,
            "mic_share_pct": mic_pct,
            "system_share_pct": sys_pct,
        }

    def get_ai_notes(self, meeting_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM ai_notes
                WHERE meeting_id = ?
                ORDER BY COALESCE(julianday(created_at), 0) DESC, id DESC
                LIMIT 1
                """,
                (meeting_id,),
            ).fetchone()
        return _row_to_dict(row)

    # ------------------------------------------------------------------
    # Chat messages
    # ------------------------------------------------------------------
    def add_chat_message(
        self,
        meeting_id: str | None,
        role: str,
        content: str,
        created_at: str | None = None,
    ) -> dict[str, Any]:
        created_at = created_at or _utc_now_iso()
        with self.connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO chat_messages (meeting_id, role, content, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (meeting_id, role, content, created_at),
            )
            message_id = cursor.lastrowid
            row = conn.execute(
                "SELECT * FROM chat_messages WHERE id = ?", (message_id,)
            ).fetchone()
        result = _row_to_dict(row)
        if result is None:  # pragma: no cover - defensive
            raise RuntimeError("Failed to read inserted row")
        return result

    def get_chat_messages(
        self,
        meeting_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        limit = min(limit, MAX_LIMIT)
        with self.connect() as conn:
            if meeting_id is None:
                rows = conn.execute(
                    """
                    SELECT * FROM (
                        SELECT * FROM chat_messages
                        WHERE meeting_id IS NULL
                        ORDER BY COALESCE(julianday(created_at), 0) DESC, id DESC
                        LIMIT ?
                    )
                    ORDER BY COALESCE(julianday(created_at), 0) ASC, id ASC
                    """,
                    (limit,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM (
                        SELECT * FROM chat_messages
                        WHERE meeting_id = ?
                        ORDER BY COALESCE(julianday(created_at), 0) DESC, id DESC
                        LIMIT ?
                    )
                    ORDER BY COALESCE(julianday(created_at), 0) ASC, id ASC
                    """,
                    (meeting_id, limit),
                ).fetchall()
        return _rows_to_dicts(rows)
