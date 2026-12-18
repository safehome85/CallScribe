"""FastAPI local backend for CallScribe (Wave 2).

Run with::

    uvicorn app.main:app --host 127.0.0.1 --port 8765

Provides meeting lifecycle endpoints, a dual-channel audio WebSocket,
live in-call AI hints, post-call processing/export and FTS5 memory chat.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import wave
import zipfile
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.config import (
    PROJECT_ROOT,
    Settings,
    get_settings,
    mask_api_key,
    update_env_file,
)
from app.db import Database
from app.exporter import export_meeting_markdown
from app.llm_client import SmallAIClient
from app.stt import (
    CHANNEL_SPEAKERS,
    AudioSessionStorage,
    DualChannelAudioProcessor,
    EchoSuppressor,
    SpeakerDiarizer,
    Transcriber,
    cleanup_expired_audio,
    denoise_pcm16,
    normalize_pcm16_agc,
)

logger = logging.getLogger(__name__)

MAX_LIVE_ASK_SEGMENTS = 200
DEFAULT_LIVE_ASK_MINUTES = 5.0


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------


class StartMeetingRequest(BaseModel):
    app_source: str | None = "manual"
    title: str | None = None


class LiveAskRequest(BaseModel):
    mode: Literal["missed", "suggest", "custom"]
    prompt: str | None = None
    minutes: float = Field(default=DEFAULT_LIVE_ASK_MINUTES, gt=0, le=240)


class SearchChatRequest(BaseModel):
    query: str = Field(min_length=1)
    meeting_id: str | None = None
    limit: int = Field(default=10, ge=1, le=50)


class UpdateMeetingRequest(BaseModel):
    title: str = Field(min_length=1, max_length=300)


class UpdateSegmentRequest(BaseModel):
    clean_text: str | None = None
    speaker: str | None = None


class RenameSpeakerRequest(BaseModel):
    old_speaker: str = Field(min_length=1)
    new_speaker: str = Field(min_length=1)


class UpdateActionItemRequest(BaseModel):
    is_done: bool


class FollowUpRequest(BaseModel):
    format: Literal["telegram", "slack", "email"] = "telegram"


class UpdateSettingsRequest(BaseModel):
    callscribe_data_dir: str | None = None
    audio_retention_days: int | None = None
    whisper_model: str | None = None
    whisper_language: str | None = None
    whisper_initial_prompt: str | None = None
    stt_provider: str | None = None
    parakeet_model: str | None = None
    groq_stt_model: str | None = None
    groq_api_key: str | None = None
    small_base_url: str | None = None
    small_primary_model: str | None = None
    small_fallback_model: str | None = None
    small_api_key: str | None = None


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------


@dataclass
class RecordingSession:
    meeting_id: str
    processor: DualChannelAudioProcessor
    storage: AudioSessionStorage
    started_monotonic: float = field(default_factory=time.monotonic)
    title_provided: bool = False
    stopped: bool = False
    paused: bool = False
    paused_at_monotonic: float | None = None
    total_paused_sec: float = 0.0
    echo_suppressor: EchoSuppressor = field(default_factory=EchoSuppressor)
    diarizer: SpeakerDiarizer = field(default_factory=SpeakerDiarizer)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    websockets: list[WebSocket] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _find_ffmpeg() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    for candidate in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if Path(candidate).is_file():
            return candidate
    return None


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_now_iso() -> str:
    return _utc_now().isoformat()


def _parse_iso(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _format_timestamp_ms(ms: Any) -> str:
    try:
        total = max(int(ms), 0) // 1000
    except (TypeError, ValueError):
        total = 0
    hours, remainder = divmod(total, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def _format_transcript_text(segments: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for seg in segments:
        text = (seg.get("clean_text") or seg.get("raw_text") or "").strip()
        if not text:
            continue
        speaker = str(seg.get("speaker") or "").strip()
        lines.append(
            f"[{_format_timestamp_ms(seg.get('start_ms'))}] {speaker}: {text}"
        )
    return "\n".join(lines)


def _parse_json_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        return []
    return parsed if isinstance(parsed, list) else []


def _parse_json_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return {}


def _serialize_ai_notes(note: dict[str, Any] | None) -> dict[str, Any] | None:
    if not note:
        return None
    return {
        "id": note.get("id"),
        "meeting_id": note.get("meeting_id"),
        "summary": note.get("summary"),
        "decisions": _parse_json_list(note.get("decisions_json")),
        "action_items": _parse_json_list(note.get("action_items_json")),
        "entities": _parse_json_dict(note.get("entities_json")),
        "model_used": note.get("model_used"),
        "created_at": note.get("created_at"),
    }


def _extract_cleanup_segments(result: Any) -> list[tuple[int, str]]:
    raw_segments = result.get("segments") if isinstance(result, dict) else getattr(result, "segments", None)
    if not isinstance(raw_segments, list):
        return []
    cleaned: list[tuple[int, str]] = []
    for item in raw_segments:
        if isinstance(item, dict):
            seg_id = item.get("id")
            clean_text = item.get("clean_text")
        else:
            seg_id = getattr(item, "id", None)
            clean_text = getattr(item, "clean_text", None)
        try:
            parsed_id = int(seg_id)
        except (TypeError, ValueError):
            continue
        if isinstance(clean_text, str):
            cleaned.append((parsed_id, clean_text.strip()))
    return cleaned


def _extract_summary(result: Any) -> dict[str, Any]:
    if hasattr(result, "model_dump"):
        data = result.model_dump()
    elif isinstance(result, dict):
        data = dict(result)
    else:
        data = {
            "title": getattr(result, "title", ""),
            "summary": getattr(result, "summary", ""),
            "decisions": getattr(result, "decisions", []),
            "action_items": getattr(result, "action_items", []),
        }
    decisions: list[str] = []
    for item in data.get("decisions") or []:
        text = str(item).strip()
        if text:
            decisions.append(text)
    action_items: list[dict[str, Any]] = []
    for item in data.get("action_items") or []:
        if hasattr(item, "model_dump"):
            item = item.model_dump()
        if isinstance(item, dict):
            action_items.append(
                {
                    "owner": str(item.get("owner") or "Неизвестно"),
                    "task": str(item.get("task") or ""),
                    "deadline": item.get("deadline"),
                }
            )
    return {
        "title": str(data.get("title") or "").strip(),
        "summary": str(data.get("summary") or "").strip(),
        "decisions": decisions,
        "action_items": action_items,
    }


def _parse_audio_frame(
    message: dict[str, Any],
) -> tuple[str, bytes] | tuple[None, str]:
    """Decode a WebSocket message into (channel, pcm16) or (None, error)."""
    raw_bytes = message.get("bytes")
    if raw_bytes is not None:
        data = bytes(raw_bytes)
        if not data:
            return None, "Empty binary frame"
        prefix = data[0]
        if prefix == 0x01:
            channel = "mic"
        elif prefix == 0x02:
            channel = "system"
        else:
            return None, f"Unknown channel prefix: 0x{prefix:02x}"
        return channel, data[1:]
    raw_text = message.get("text")
    if raw_text is not None:
        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError:
            return None, "Invalid JSON frame"
        if not isinstance(payload, dict):
            return None, "JSON frame must be an object"
        channel = payload.get("channel")
        if channel not in CHANNEL_SPEAKERS:
            return None, "JSON frame 'channel' must be 'mic' or 'system'"
        b64 = payload.get("pcm16_b64")
        if not isinstance(b64, str) or not b64:
            return None, "JSON frame requires non-empty 'pcm16_b64'"
        try:
            pcm = base64.b64decode(b64, validate=True)
        except (binascii.Error, ValueError):
            return None, "Invalid base64 in 'pcm16_b64'"
        return channel, pcm
    return None, "Unsupported WebSocket frame"


def _summary_event(segment: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "transcript",
        "segment_id": segment["id"],
        "speaker": segment["speaker"],
        "channel": segment["channel"],
        "text": segment.get("raw_text") or "",
        "start_ms": segment["start_ms"],
        "end_ms": segment["end_ms"],
        "is_final": True,
    }


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def create_app(
    settings: Settings | None = None,
    *,
    db: Database | None = None,
    llm_client: Any | None = None,
    transcriber: Any | None = None,
    audio_converter: Callable[[Path, Path], Any] | None = None,
    processor_factory: Callable[[], DualChannelAudioProcessor] | None = None,
    env_path: Path | None = None,
) -> FastAPI:
    """Create a CallScribe FastAPI app (dependency injection for tests)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        cfg = settings or get_settings()
        data_dir = Path(cfg.callscribe_data_dir).expanduser()
        data_dir.mkdir(parents=True, exist_ok=True)
        app.state.settings = cfg
        app.state.data_dir = data_dir
        app.state.env_path = env_path or (PROJECT_ROOT / ".env")
        app.state.audio_converter = audio_converter
        app.state.processor_factory = processor_factory
        app.state.sessions = {}

        database = db if db is not None else Database(data_dir / "callscribe.db")
        database.init_db()
        app.state.db = database

        # Recover meetings left mid-processing by an interrupted previous run.
        try:
            with database.connect() as conn:
                conn.execute(
                    "UPDATE meetings SET status = 'error' WHERE status = 'processing'"
                )
        except Exception as exc:  # noqa: BLE001 - recovery must never block startup
            logger.warning("Stale meeting recovery failed: %s", type(exc).__name__)

        # Expired audio retention cleanup on startup.
        try:
            expired = cleanup_expired_audio(data_dir, cfg.audio_retention_days)
            if expired:
                with database.connect() as conn:
                    for path in expired:
                        conn.execute(
                            "UPDATE meetings SET audio_path = NULL WHERE audio_path = ?",
                            (str(path),),
                        )
        except Exception as exc:  # noqa: BLE001 - cleanup must never block startup
            logger.warning("Audio retention cleanup failed: %s", type(exc).__name__)

        # Small AI SDK client: optional, gracefully disabled without a key.
        client: Any | None
        if llm_client is not None:
            client = llm_client
        elif cfg.has_small_api_key:
            try:
                client = SmallAIClient(
                    api_key=cfg.small_api_key,
                    base_url=cfg.small_base_url,
                    primary_model=cfg.small_primary_model,
                    fallback_model=cfg.small_fallback_model,
                )
            except Exception as exc:  # noqa: BLE001 - optional LLM client
                logger.warning(
                    "Small AI client disabled: %s", type(exc).__name__
                )
                client = None
        else:
            logger.warning(
                "SMALL_API_KEY is not configured: LLM features disabled "
                "(local STT still works)."
            )
            client = None
        app.state.llm = client

        lang_setting = None if cfg.whisper_language.strip().lower() in ("", "auto") else cfg.whisper_language.strip()
        stt_engine = (
            transcriber
            if transcriber is not None
            else Transcriber(
                model=cfg.whisper_model,
                initial_prompt=cfg.whisper_initial_prompt,
                language=lang_setting,
                stt_provider=cfg.stt_provider,
                parakeet_model=cfg.parakeet_model,
                groq_api_key=cfg.groq_api_key,
                groq_model=cfg.groq_stt_model,
            )
        )
        app.state.transcriber = stt_engine
        app.state.model_loading = False
        app.state.warmup_lock = asyncio.Lock()

        try:
            yield
        finally:
            for session in list(app.state.sessions.values()):
                try:
                    session.storage.close()
                except Exception:  # pragma: no cover - defensive
                    pass
            app.state.sessions.clear()
            try:
                database.close()
            except Exception:  # pragma: no cover - defensive
                pass

    app = FastAPI(
        title="CallScribe Backend",
        version="0.2.0",
        lifespan=lifespan,
    )

    # ------------------------------------------------------------------
    # Internal helpers bound to the app
    # ------------------------------------------------------------------

    def _get_session(meeting_id: str) -> RecordingSession | None:
        return app.state.sessions.get(meeting_id)

    def _create_session(
        meeting: dict[str, Any], *, title_provided: bool = False
    ) -> RecordingSession:
        existing = app.state.sessions.get(meeting["id"])
        if existing is not None:
            return existing
        settings_obj: Settings = app.state.settings
        factory = app.state.processor_factory
        if callable(factory):
            processor = factory()
        else:
            use_silero = getattr(app.state.transcriber, "transcribe_fn", None) is None
            processor = DualChannelAudioProcessor(
                use_silero=use_silero,
                pre_speech_ms=300 if use_silero else 0,
                silence_ms=900 if use_silero else 600,
                min_utterance_ms=450 if use_silero else 0,
            )
        storage = AudioSessionStorage(
            settings_obj.callscribe_data_dir,
            meeting["id"],
            converter=app.state.audio_converter,
        )
        session = RecordingSession(
            meeting_id=meeting["id"],
            processor=processor,
            storage=storage,
            title_provided=title_provided,
        )
        app.state.sessions[meeting["id"]] = session
        return session

    async def _transcribe_utterance(
        utterance: Any, transcriber_obj: Any, *, allow_cloud: bool = True
    ) -> Any | None:
        try:
            pcm = utterance.pcm16
            if getattr(transcriber_obj, "transcribe_fn", None) is None:
                pcm = normalize_pcm16_agc(pcm)
            if allow_cloud:
                return await asyncio.to_thread(transcriber_obj.transcribe, pcm)
            return await asyncio.to_thread(
                lambda: transcriber_obj.transcribe(pcm, allow_cloud=False)
            )
        except Exception as exc:  # noqa: BLE001 - one bad utterance shouldn't kill WS
            logger.warning(
                "Transcription failed for %s utterance %d-%d ms: %s",
                utterance.channel,
                utterance.start_ms,
                utterance.end_ms,
                type(exc).__name__,
            )
            return None

    async def _process_utterances(
        session: RecordingSession,
        utterances: list[Any],
        *,
        allow_stopped: bool = False,
    ) -> list[dict[str, Any]]:
        database: Database = app.state.db
        transcriber_obj = app.state.transcriber
        events: list[dict[str, Any]] = []
        for utterance in utterances:
            if session.stopped and not allow_stopped:
                break
            result = await _transcribe_utterance(utterance, transcriber_obj)
            if result is None:
                events.append(
                    {
                        "type": "error",
                        "message": "Transcription failed for an audio segment",
                    }
                )
                continue
            text = (getattr(result, "text", "") or "").strip()
            if not text:
                continue
            if session.stopped and not allow_stopped:
                break
            speaker_label = utterance.speaker
            if utterance.channel == "system":
                speaker_label = session.diarizer.identify(
                    utterance.pcm16, default_label=utterance.speaker
                )
                session.echo_suppressor.record_system(
                    text, utterance.start_ms, utterance.end_ms
                )
            elif utterance.channel == "mic" and session.echo_suppressor.is_echo(
                text, utterance.start_ms, utterance.end_ms
            ):
                logger.debug(
                    "Suppressed echo duplicate on mic (%d-%d ms)",
                    utterance.start_ms,
                    utterance.end_ms,
                )
                continue
            language = getattr(result, "language", None)
            segment = database.add_segment(
                session.meeting_id,
                speaker_label,
                utterance.channel,
                utterance.start_ms,
                utterance.end_ms,
                text,
                language=language,
            )
            events.append(_summary_event(segment))
        return events

    async def _process_partial(
        session: RecordingSession, partial: Any
    ) -> list[dict[str, Any]]:
        if session.stopped or session.paused:
            return []
        result = await _transcribe_utterance(
            partial, app.state.transcriber, allow_cloud=False
        )
        if result is None or session.stopped or session.paused:
            return []
        text = (getattr(result, "text", "") or "").strip()
        if not text:
            return []
        return [
            {
                "type": "transcript",
                "segment_id": None,
                "speaker": partial.speaker,
                "channel": partial.channel,
                "text": text,
                "start_ms": partial.start_ms,
                "end_ms": partial.end_ms,
                "is_final": False,
            }
        ]

    def _reexport_meeting(meeting_id: str) -> str | None:
        database: Database = app.state.db
        cfg: Settings = app.state.settings
        meeting = database.get_meeting(meeting_id)
        if meeting is None:
            return None
        segments = database.get_segments(meeting_id)
        ai_notes = database.get_ai_notes(meeting_id)
        old_md = meeting.get("markdown_path")
        markdown_path = export_meeting_markdown(
            meeting=meeting,
            segments=segments,
            ai_notes=ai_notes,
            output_dir=cfg.callscribe_data_dir,
        )
        if old_md and str(markdown_path) != old_md:
            try:
                old_path = Path(old_md)
                if old_path.is_file():
                    old_path.unlink()
            except OSError:
                pass
        database.update_meeting(meeting_id, markdown_path=str(markdown_path))
        return str(markdown_path)

    async def _embed_meeting_segments(
        meeting_id: str, segments: list[dict[str, Any]]
    ) -> None:
        llm = app.state.llm
        database: Database = app.state.db
        if llm is None or not segments or not hasattr(llm, "embed_texts"):
            return
        texts = [
            (seg.get("clean_text") or seg.get("raw_text") or "").strip()
            for seg in segments
        ]
        non_empty = [(seg, txt) for seg, txt in zip(segments, texts) if txt]
        if not non_empty:
            return
        vectors = await asyncio.to_thread(
            llm.embed_texts, [txt for _, txt in non_empty]
        )
        if not vectors or len(vectors) != len(non_empty):
            return
        for (seg, _), vec in zip(non_empty, vectors):
            if isinstance(seg.get("id"), int) and vec:
                database.upsert_segment_embedding(seg["id"], meeting_id, vec)

    async def _broadcast(session: RecordingSession, events: list[dict[str, Any]]) -> None:
        if not events:
            return
        dead: list[WebSocket] = []
        for websocket in list(session.websockets):
            failed = False
            for event in events:
                try:
                    await websocket.send_json(event)
                except Exception:  # noqa: BLE001 - client may have disconnected
                    failed = True
                    break
            if failed:
                dead.append(websocket)
        for websocket in dead:
            if websocket in session.websockets:
                session.websockets.remove(websocket)

    async def _process_chunk(
        session: RecordingSession, channel: str, pcm: bytes
    ) -> list[dict[str, Any]]:
        if not pcm:
            return []
        partial: Any | None = None
        async with session.lock:
            if session.stopped or session.paused:
                return []
            session.storage.append_pcm(channel, pcm)
            utterances = session.processor.process_chunk(channel, pcm)
            if not utterances and hasattr(session.processor, "pop_partial"):
                partial = session.processor.pop_partial(channel)
        if utterances:
            return await _process_utterances(session, utterances)
        if partial is not None:
            return await _process_partial(session, partial)
        return []

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------

    @app.get("/health")
    async def health() -> dict[str, Any]:
        cfg: Settings = app.state.settings
        transcriber_obj = app.state.transcriber
        available = (
            transcriber_obj.is_available()
            if hasattr(transcriber_obj, "is_available")
            else True
        )
        loaded = bool(getattr(transcriber_obj, "model_loaded", False))
        llm_configured = app.state.llm is not None
        stt_info = {
            "model": cfg.whisper_model,
            "provider": cfg.stt_provider,
            "groq_configured": cfg.has_groq_api_key,
            "available": bool(available),
            "loaded": loaded,
            "model_loading": bool(getattr(app.state, "model_loading", False)),
        }
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        memory_mb = round(
            rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024, 1
        )
        llm_info = {
            "configured": llm_configured,
            "available": llm_configured,
            "primary_model": cfg.small_primary_model,
            "fallback_model": cfg.small_fallback_model,
        }
        return {
            "status": "ok",
            "memory_mb": memory_mb,
            "stt": stt_info,
            "whisper": stt_info,
            "llm": llm_info,
            "llm_available": llm_configured,
        }

    @app.post("/api/stt/warmup")
    async def warmup_stt() -> dict[str, Any]:
        transcriber_obj = app.state.transcriber
        if getattr(transcriber_obj, "model_loaded", False) or (
            getattr(transcriber_obj, "transcribe_fn", None) is not None
        ):
            return {"status": "loaded", "model_loaded": True}
        async with app.state.warmup_lock:
            if getattr(transcriber_obj, "model_loaded", False):
                return {"status": "loaded", "model_loaded": True}
            app.state.model_loading = True
            try:
                silence = b"\x00" * 16000
                await asyncio.to_thread(transcriber_obj.transcribe, silence)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Whisper warmup failed: %s", type(exc).__name__)
            finally:
                app.state.model_loading = False
        loaded = bool(getattr(transcriber_obj, "model_loaded", False))
        return {"status": "loaded" if loaded else "error", "model_loaded": loaded}

    # ------------------------------------------------------------------
    # Meetings CRUD
    # ------------------------------------------------------------------

    @app.post("/api/meetings/start")
    async def start_meeting(payload: StartMeetingRequest | None = None) -> dict[str, Any]:
        database: Database = app.state.db
        body = payload or StartMeetingRequest()
        title_provided = bool(body.title and body.title.strip())
        if title_provided:
            title = body.title.strip()  # type: ignore[union-attr]
        else:
            title = "Созвон " + _utc_now().strftime("%Y-%m-%d %H:%M")
        meeting = database.create_meeting(
            title=title,
            app_source=(body.app_source or "manual"),
            status="recording",
        )
        _create_session(meeting, title_provided=title_provided)
        return {"meeting_id": meeting["id"]}

    @app.get("/api/meetings")
    async def list_meetings(
        limit: int = Query(default=100, ge=1, le=1000),
        offset: int = Query(default=0, ge=0),
        status: str | None = Query(default=None),
    ) -> list[dict[str, Any]]:
        database: Database = app.state.db
        return database.list_meetings(limit=limit, offset=offset, status=status)

    @app.get("/api/meetings/{meeting_id}")
    async def get_meeting(meeting_id: str) -> dict[str, Any]:
        database: Database = app.state.db
        meeting = database.get_meeting(meeting_id)
        if meeting is None:
            raise HTTPException(status_code=404, detail="Meeting not found")
        segments = database.get_segments(meeting_id)
        notes = _serialize_ai_notes(database.get_ai_notes(meeting_id))
        detail = dict(meeting)
        detail["meeting"] = meeting
        detail["segments"] = segments
        detail["ai_notes"] = notes
        return detail

    @app.delete("/api/meetings/{meeting_id}")
    async def delete_meeting(meeting_id: str) -> dict[str, Any]:
        database: Database = app.state.db
        meeting = database.get_meeting(meeting_id)
        if meeting is None:
            raise HTTPException(status_code=404, detail="Meeting not found")
        session = app.state.sessions.pop(meeting_id, None)
        if session is not None:
            async with session.lock:
                session.stopped = True
                try:
                    session.storage.cleanup()
                except Exception:  # noqa: BLE001 - defensive
                    pass
        deleted = database.delete_meeting(meeting_id)
        for media_field in ("audio_path", "markdown_path"):
            raw_path = meeting.get(media_field)
            if isinstance(raw_path, str) and raw_path.strip():
                try:
                    path = Path(raw_path).expanduser()
                    if path.is_file():
                        path.unlink()
                except OSError:
                    logger.warning("Failed to remove %s for deleted meeting", media_field)
        return {"deleted": deleted, "meeting_id": meeting_id}

    @app.get("/api/meetings/{meeting_id}/audio")
    async def get_meeting_audio(meeting_id: str) -> FileResponse:
        database: Database = app.state.db
        meeting = database.get_meeting(meeting_id)
        if meeting is None:
            raise HTTPException(status_code=404, detail="Meeting not found")
        raw_path = meeting.get("audio_path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise HTTPException(status_code=404, detail="Audio file not available")
        audio_file = Path(raw_path).expanduser()
        if not audio_file.is_file():
            raise HTTPException(status_code=404, detail="Audio file not found on disk")
        return FileResponse(
            path=audio_file,
            media_type="audio/mp4",
            filename=audio_file.name,
        )

    @app.patch("/api/meetings/{meeting_id}")
    async def update_meeting(
        meeting_id: str, payload: UpdateMeetingRequest
    ) -> dict[str, Any]:
        database: Database = app.state.db
        meeting = database.get_meeting(meeting_id)
        if meeting is None:
            raise HTTPException(status_code=404, detail="Meeting not found")
        clean_title = payload.title.strip()
        if not clean_title:
            raise HTTPException(status_code=400, detail="Title cannot be empty")
        updated = database.update_meeting(meeting_id, title=clean_title)
        _reexport_meeting(meeting_id)
        return database.get_meeting(meeting_id) or updated or {}

    @app.patch("/api/segments/{segment_id}")
    async def update_segment(
        segment_id: int, payload: UpdateSegmentRequest
    ) -> dict[str, Any]:
        database: Database = app.state.db
        existing = database.get_segment(segment_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="Segment not found")
        clean_text = payload.clean_text.strip() if payload.clean_text is not None else None
        speaker = payload.speaker.strip() if payload.speaker is not None else None
        updated = database.update_segment(
            segment_id, clean_text=clean_text, speaker=speaker
        )
        _reexport_meeting(existing["meeting_id"])
        return updated or {}

    @app.post("/api/meetings/{meeting_id}/speakers/rename")
    async def rename_speaker(
        meeting_id: str, payload: RenameSpeakerRequest
    ) -> dict[str, Any]:
        database: Database = app.state.db
        if database.get_meeting(meeting_id) is None:
            raise HTTPException(status_code=404, detail="Meeting not found")
        old_name = payload.old_speaker.strip()
        new_name = payload.new_speaker.strip()
        if not old_name or not new_name:
            raise HTTPException(status_code=400, detail="Speaker names cannot be empty")
        updated_count = database.rename_speaker(meeting_id, old_name, new_name)
        _reexport_meeting(meeting_id)
        return {
            "meeting_id": meeting_id,
            "updated_count": updated_count,
            "old_speaker": old_name,
            "new_speaker": new_name,
        }

    @app.post("/api/meetings/import")
    async def import_meeting_media(
        file: UploadFile = File(...),
        title: str | None = Form(default=None),
    ) -> dict[str, Any]:
        database: Database = app.state.db
        cfg: Settings = app.state.settings
        transcriber_obj = app.state.transcriber
        filename = Path(file.filename or "imported_audio.m4a").name
        clean_title = (
            title.strip()
            if isinstance(title, str) and title.strip()
            else Path(filename).stem or ("Импорт " + _utc_now().strftime("%Y-%m-%d %H:%M"))
        )
        meeting = database.create_meeting(
            title=clean_title,
            app_source="import",
            status="processing",
        )
        meeting_id = meeting["id"]

        def _decode_to_pcm16(src_path: Path) -> bytes:
            # Fast native path for 16 kHz mono PCM16 WAV (useful in tests too)
            if src_path.suffix.lower() == ".wav":
                try:
                    with wave.open(str(src_path), "rb") as wf:
                        if (
                            wf.getnchannels() == 1
                            and wf.getsampwidth() == 2
                            and wf.getframerate() == 16000
                        ):
                            return wf.readframes(wf.getnframes())
                except wave.Error:
                    pass
            ffmpeg_bin = _find_ffmpeg()
            if not ffmpeg_bin:
                raise RuntimeError("ffmpeg is required to import non-WAV media files")
            cmd = [
                ffmpeg_bin,
                "-y",
                "-i",
                str(src_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "s16le",
                "pipe:1",
            ]
            proc = subprocess.run(cmd, capture_output=True, check=False)
            if proc.returncode != 0 or not proc.stdout:
                raise RuntimeError(
                    f"ffmpeg failed ({proc.returncode}): {proc.stderr.decode('utf-8', 'ignore')[:200]}"
                )
            return proc.stdout

        storage = AudioSessionStorage(
            cfg.callscribe_data_dir,
            meeting_id,
            converter=app.state.audio_converter,
        )
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_path = Path(tmp_dir) / filename
                content = await file.read()
                if not content:
                    raise HTTPException(status_code=400, detail="Uploaded file is empty")
                tmp_path.write_bytes(content)
                pcm_bytes = await asyncio.to_thread(_decode_to_pcm16, tmp_path)

            storage.append_pcm("mic", pcm_bytes)
            duration_sec = max(len(pcm_bytes) // (16000 * 2), 0)

            use_silero = getattr(transcriber_obj, "transcribe_fn", None) is None
            processor = DualChannelAudioProcessor(
                use_silero=use_silero,
                pre_speech_ms=300 if use_silero else 0,
                silence_ms=900 if use_silero else 600,
                min_utterance_ms=450 if use_silero else 0,
            )
            chunk_size = 16000 * 2  # 1s chunks
            utterances: list[Any] = []
            for offset in range(0, len(pcm_bytes), chunk_size):
                utterances.extend(
                    processor.process_chunk("mic", pcm_bytes[offset : offset + chunk_size])
                )
            utterances.extend(processor.flush_channel("mic"))

            for utt in utterances:
                result = await _transcribe_utterance(utt, transcriber_obj)
                if result is None:
                    continue
                text = (getattr(result, "text", "") or "").strip()
                if not text:
                    continue
                database.add_segment(
                    meeting_id,
                    utt.speaker,
                    utt.channel,
                    utt.start_ms,
                    utt.end_ms,
                    text,
                    language=getattr(result, "language", None),
                )

            m4a_path: Path | None = None
            try:
                m4a_path = await asyncio.to_thread(storage.finalize)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Import audio finalize failed: %s", type(exc).__name__)
            storage.close()

            database.update_meeting(
                meeting_id,
                ended_at=_utc_now_iso(),
                duration_sec=duration_sec,
                audio_path=str(m4a_path) if m4a_path else None,
            )

            segments = database.get_segments(meeting_id)
            llm = app.state.llm
            if llm is not None and segments:
                transcript_text = _format_transcript_text(segments)
                if transcript_text.strip():
                    try:
                        summary_result = await asyncio.to_thread(
                            llm.summarize_meeting, transcript_text
                        )
                        summary_payload = _extract_summary(summary_result)
                        entities_dict: dict[str, Any] | None = None
                        if hasattr(llm, "extract_entities"):
                            try:
                                ent_res = await asyncio.to_thread(
                                    llm.extract_entities, transcript_text
                                )
                                entities_dict = (
                                    ent_res.model_dump()
                                    if hasattr(ent_res, "model_dump")
                                    else dict(ent_res)
                                )
                            except Exception:  # noqa: BLE001
                                entities_dict = None
                        database.save_ai_notes(
                            meeting_id,
                            summary=summary_payload["summary"],
                            decisions=summary_payload["decisions"],
                            action_items=summary_payload["action_items"],
                            entities=entities_dict,
                            model_used=getattr(llm, "primary_model", None)
                            or cfg.small_primary_model,
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Import summary failed: %s", type(exc).__name__)

            md_path = _reexport_meeting(meeting_id)
            await _embed_meeting_segments(meeting_id, segments)
            database.update_meeting(meeting_id, status="ready")
            return {
                "meeting_id": meeting_id,
                "status": "ready",
                "title": clean_title,
                "markdown_path": md_path,
                "segments_count": len(segments),
            }
        except HTTPException:
            database.delete_meeting(meeting_id)
            raise
        except Exception as exc:  # noqa: BLE001
            storage.close()
            database.update_meeting(meeting_id, status="error")
            raise HTTPException(
                status_code=500, detail=f"Import failed: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Audio WebSocket
    # ------------------------------------------------------------------

    @app.websocket("/ws/audio/{meeting_id}")
    async def audio_websocket(websocket: WebSocket, meeting_id: str) -> None:
        database: Database = app.state.db
        meeting = database.get_meeting(meeting_id)
        if meeting is None:
            await websocket.accept()
            await websocket.send_json(
                {"type": "error", "message": "Meeting not found"}
            )
            await websocket.close(code=4404)
            return
        existing_session = _get_session(meeting_id)
        if meeting.get("status") != "recording" or (
            existing_session is not None and existing_session.stopped
        ):
            await websocket.accept()
            await websocket.close(code=1008)
            return
        await websocket.accept()
        session = existing_session or _create_session(meeting)
        session.websockets.append(websocket)
        try:
            while True:
                message = await websocket.receive()
                if message.get("type") == "websocket.disconnect":
                    break
                parsed = _parse_audio_frame(message)
                channel, payload = parsed
                if channel is None:
                    await websocket.send_json(
                        {"type": "error", "message": str(payload)}
                    )
                    continue
                events = await _process_chunk(session, channel, payload)
                for event in events:
                    await websocket.send_json(event)
                if session.stopped:
                    try:
                        await websocket.close(code=1008)
                    except Exception:  # noqa: BLE001 - already closed
                        pass
                    break
        except WebSocketDisconnect:
            pass
        except Exception as exc:  # noqa: BLE001 - close cleanly on protocol errors
            logger.warning(
                "WebSocket error for meeting %s: %s", meeting_id, type(exc).__name__
            )
        finally:
            if websocket in session.websockets:
                session.websockets.remove(websocket)

    # ------------------------------------------------------------------
    # Stop / post-processing / export
    # ------------------------------------------------------------------

    @app.post("/api/meetings/{meeting_id}/pause")
    async def pause_meeting(meeting_id: str) -> dict[str, Any]:
        database: Database = app.state.db
        meeting = database.get_meeting(meeting_id)
        if meeting is None:
            raise HTTPException(status_code=404, detail="Meeting not found")
        if meeting.get("status") != "recording":
            raise HTTPException(
                status_code=409,
                detail=f"Meeting cannot be paused in status '{meeting.get('status')}'",
            )
        session = _get_session(meeting_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Active session not found")
        async with session.lock:
            if not session.paused:
                session.paused = True
                session.paused_at_monotonic = time.monotonic()
        return {
            "meeting_id": meeting_id,
            "paused": True,
            "total_paused_sec": round(session.total_paused_sec, 2),
        }

    @app.post("/api/meetings/{meeting_id}/resume")
    async def resume_meeting(meeting_id: str) -> dict[str, Any]:
        database: Database = app.state.db
        meeting = database.get_meeting(meeting_id)
        if meeting is None:
            raise HTTPException(status_code=404, detail="Meeting not found")
        if meeting.get("status") != "recording":
            raise HTTPException(
                status_code=409,
                detail=f"Meeting cannot be resumed in status '{meeting.get('status')}'",
            )
        session = _get_session(meeting_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Active session not found")
        async with session.lock:
            if session.paused:
                if session.paused_at_monotonic is not None:
                    session.total_paused_sec += max(
                        time.monotonic() - session.paused_at_monotonic, 0.0
                    )
                session.paused = False
                session.paused_at_monotonic = None
        return {
            "meeting_id": meeting_id,
            "paused": False,
            "total_paused_sec": round(session.total_paused_sec, 2),
        }

    @app.post("/api/meetings/{meeting_id}/stop")
    async def stop_meeting(meeting_id: str) -> dict[str, Any]:
        database: Database = app.state.db
        cfg: Settings = app.state.settings
        meeting = database.get_meeting(meeting_id)
        if meeting is None:
            raise HTTPException(status_code=404, detail="Meeting not found")
        if meeting.get("status") != "recording":
            raise HTTPException(
                status_code=409,
                detail=(
                    "Meeting cannot be stopped in status "
                    f"'{meeting.get('status')}'"
                ),
            )

        session = _get_session(meeting_id)
        flush_events: list[dict[str, Any]] = []
        m4a_path: Path | None = None
        if session is not None:
            async with session.lock:
                session.stopped = True
            for websocket in list(session.websockets):
                try:
                    await websocket.close(code=1008)
                except Exception:  # noqa: BLE001 - already disconnected
                    pass
            session.websockets.clear()
            async with session.lock:
                utterances = session.processor.flush()
                flush_events = await _process_utterances(
                    session, utterances, allow_stopped=True
                )
                await _broadcast(session, flush_events)
                try:
                    m4a_path = await asyncio.to_thread(session.storage.finalize)
                except Exception as exc:  # noqa: BLE001 - export must still complete
                    logger.warning(
                        "Audio conversion failed for meeting %s: %s",
                        meeting_id,
                        type(exc).__name__,
                    )
                    m4a_path = None
                session.storage.close()

        now_dt = _utc_now()
        elapsed_sec = 0
        started_dt = _parse_iso(meeting.get("started_at"))
        if started_dt is not None:
            elapsed_sec = max(int((now_dt - started_dt).total_seconds()), 0)
        if session is not None:
            if session.paused and session.paused_at_monotonic is not None:
                session.total_paused_sec += max(
                    time.monotonic() - session.paused_at_monotonic, 0.0
                )
                session.paused = False
                session.paused_at_monotonic = None
            active_sec = max(
                int(time.monotonic() - session.started_monotonic - session.total_paused_sec),
                0,
            )
            elapsed_sec = max(elapsed_sec - int(session.total_paused_sec), active_sec)

        update_fields: dict[str, Any] = {
            "status": "processing",
            "ended_at": now_dt.isoformat(),
            "duration_sec": elapsed_sec,
        }
        if m4a_path is not None:
            update_fields["audio_path"] = str(m4a_path)
        database.update_meeting(meeting_id, **update_fields)

        llm = app.state.llm
        title_provided = session.title_provided if session is not None else False

        # Optional LLM transcript cleanup.
        segments = database.get_segments(meeting_id)
        if llm is not None and segments:
            try:
                cleanup_result = await asyncio.to_thread(llm.clean_transcript, segments)
                valid_ids = {seg["id"] for seg in segments}
                for seg_id, clean_text in _extract_cleanup_segments(cleanup_result):
                    if seg_id in valid_ids and clean_text:
                        database.set_segment_clean_text(seg_id, clean_text)
                segments = database.get_segments(meeting_id)
            except Exception as exc:  # noqa: BLE001 - optional postprocessing
                logger.warning(
                    "Transcript cleanup failed for meeting %s: %s",
                    meeting_id,
                    type(exc).__name__,
                )

        # Optional LLM summary / decisions / action items.
        ai_notes: dict[str, Any] | None = None
        summary_payload: dict[str, Any] | None = None
        if llm is not None and segments:
            transcript_text = _format_transcript_text(segments)
            if transcript_text.strip():
                try:
                    summary_result = await asyncio.to_thread(
                        llm.summarize_meeting, transcript_text
                    )
                    summary_payload = _extract_summary(summary_result)
                    entities_dict: dict[str, Any] | None = None
                    if hasattr(llm, "extract_entities"):
                        try:
                            ent_res = await asyncio.to_thread(
                                llm.extract_entities, transcript_text
                            )
                            entities_dict = (
                                ent_res.model_dump()
                                if hasattr(ent_res, "model_dump")
                                else dict(ent_res)
                            )
                        except Exception:  # noqa: BLE001
                            entities_dict = None
                    model_used = (
                        getattr(llm, "primary_model", None)
                        or cfg.small_primary_model
                    )
                    database.save_ai_notes(
                        meeting_id,
                        summary=summary_payload["summary"],
                        decisions=summary_payload["decisions"],
                        action_items=summary_payload["action_items"],
                        entities=entities_dict,
                        model_used=str(model_used) if model_used else None,
                    )
                    if (
                        summary_payload["title"]
                        and not title_provided
                    ):
                        database.update_meeting(
                            meeting_id, title=summary_payload["title"]
                        )
                except Exception as exc:  # noqa: BLE001 - optional postprocessing
                    logger.warning(
                        "Meeting summarization failed for %s: %s",
                        meeting_id,
                        type(exc).__name__,
                    )

        ai_notes = database.get_ai_notes(meeting_id)
        updated_meeting = database.get_meeting(meeting_id)
        if updated_meeting is None:
            raise HTTPException(status_code=404, detail="Meeting not found")
        segments = database.get_segments(meeting_id)

        output_dir = Path(cfg.callscribe_data_dir).expanduser()
        markdown_path = await asyncio.to_thread(
            export_meeting_markdown,
            updated_meeting,
            segments,
            ai_notes,
            output_dir,
        )

        audio_path_value: str | None = updated_meeting.get("audio_path")
        if (
            cfg.audio_retention_days == 0
            and m4a_path is not None
            and m4a_path.exists()
        ):
            try:
                m4a_path.unlink()
            except OSError:
                logger.warning("Failed to delete audio immediately after stop")
            audio_path_value = None

        updated_meeting = database.update_meeting(
            meeting_id,
            status="ready",
            markdown_path=str(markdown_path),
            audio_path=audio_path_value,
        )
        await _embed_meeting_segments(meeting_id, segments)
        if session is not None:
            app.state.sessions.pop(meeting_id, None)

        if (
            elapsed_sec > 15
            and m4a_path is not None
            and m4a_path.is_file()
            and getattr(app.state.transcriber, "transcribe_fn", None) is None
        ):
            asyncio.create_task(_run_pass2_background(meeting_id, m4a_path))

        serialized_notes = _serialize_ai_notes(ai_notes)
        return {
            "meeting_id": meeting_id,
            "status": "ready",
            "meeting": updated_meeting,
            "audio_path": audio_path_value,
            "markdown_path": str(markdown_path),
            "summary": serialized_notes.get("summary") if serialized_notes else None,
            "decisions": serialized_notes.get("decisions") if serialized_notes else [],
            "action_items": (
                serialized_notes.get("action_items") if serialized_notes else []
            ),
            "segments": segments,
            "transcript_events": flush_events,
        }

    # ------------------------------------------------------------------
    # Live AI hints
    # ------------------------------------------------------------------

    @app.post("/api/meetings/{meeting_id}/live-ask")
    async def live_ask(meeting_id: str, payload: LiveAskRequest) -> dict[str, Any]:
        database: Database = app.state.db
        meeting = database.get_meeting(meeting_id)
        if meeting is None:
            raise HTTPException(status_code=404, detail="Meeting not found")
        llm = app.state.llm
        if llm is None:
            raise HTTPException(
                status_code=503,
                detail="SMALL_API_KEY is not configured: live AI hints are disabled",
            )
        if payload.mode == "custom" and (
            payload.prompt is None or not payload.prompt.strip()
        ):
            raise HTTPException(
                status_code=400, detail="mode 'custom' requires a non-empty prompt"
            )

        segments = database.get_segments(meeting_id)
        if segments:
            max_end_ms = max(int(seg.get("end_ms") or 0) for seg in segments)
            cutoff_ms = max_end_ms - int(payload.minutes * 60 * 1000)
            recent = [
                seg
                for seg in segments
                if int(seg.get("end_ms") or 0) >= cutoff_ms
            ]
        else:
            recent = []
        if len(recent) > MAX_LIVE_ASK_SEGMENTS:
            recent = recent[-MAX_LIVE_ASK_SEGMENTS:]
        transcript_tail = _format_transcript_text(recent)
        try:
            answer = await asyncio.to_thread(
                llm.live_ask, transcript_tail, payload.mode, payload.prompt
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            logger.warning("Live ask failed for %s: %s", meeting_id, type(exc).__name__)
            raise HTTPException(
                status_code=502, detail="Live AI request failed"
            ) from exc
        return {
            "meeting_id": meeting_id,
            "mode": payload.mode,
            "answer": answer,
        }

    # ------------------------------------------------------------------
    # Memory search chat
    # ------------------------------------------------------------------

    @app.post("/api/search-chat")
    async def search_chat(payload: SearchChatRequest) -> dict[str, Any]:
        database: Database = app.state.db
        if payload.meeting_id is not None:
            if database.get_meeting(payload.meeting_id) is None:
                raise HTTPException(status_code=404, detail="Meeting not found")
        llm = app.state.llm
        query_vector: list[float] | None = None
        if llm is not None and hasattr(llm, "embed_texts"):
            vecs = await asyncio.to_thread(llm.embed_texts, [payload.query])
            if vecs and len(vecs) == 1:
                query_vector = vecs[0]
        hits = database.hybrid_search_segments(
            payload.query,
            query_vector=query_vector,
            limit=payload.limit,
            meeting_id=payload.meeting_id,
        )
        chunks: list[dict[str, Any]] = []
        for hit in hits:
            text = (hit.get("clean_text") or hit.get("raw_text") or "").strip()
            chunks.append(
                {
                    "meeting_id": hit.get("meeting_id"),
                    "meeting_title": hit.get("meeting_title"),
                    "title": hit.get("meeting_title"),
                    "date": hit.get("meeting_started_at"),
                    "started_at": hit.get("meeting_started_at"),
                    "speaker": hit.get("speaker"),
                    "text": text,
                    "snippet": hit.get("snippet"),
                    "segment_id": hit.get("id"),
                    "start_ms": hit.get("start_ms"),
                }
            )
        llm = app.state.llm
        answer: str | None = None
        llm_used = False
        if llm is not None:
            try:
                answer = await asyncio.to_thread(
                    llm.rag_answer, payload.query, chunks
                )
                llm_used = True
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Search chat LLM failed: %s", type(exc).__name__
                )
                raise HTTPException(
                    status_code=502, detail="Search chat AI request failed"
                ) from exc

        try:
            database.add_chat_message(payload.meeting_id, "user", payload.query)
            if answer:
                database.add_chat_message(payload.meeting_id, "assistant", answer)
        except Exception as exc:  # noqa: BLE001 - chat log is best-effort
            logger.warning("Failed to persist chat message: %s", type(exc).__name__)

        return {
            "query": payload.query,
            "answer": answer,
            "hits": hits,
            "sources": chunks,
            "llm_used": llm_used,
            "meeting_id": payload.meeting_id,
        }

    # ------------------------------------------------------------------
    # Action Items tracker & Follow-up generator
    # ------------------------------------------------------------------

    @app.get("/api/action-items")
    async def list_action_items(
        only_open: bool = Query(default=False),
        limit: int = Query(default=200, ge=1, le=1000),
    ) -> list[dict[str, Any]]:
        database: Database = app.state.db
        return database.list_action_items(only_open=only_open, limit=limit)

    @app.patch("/api/action-items/{item_id}")
    async def update_action_item(
        item_id: int, payload: UpdateActionItemRequest
    ) -> dict[str, Any]:
        database: Database = app.state.db
        updated = database.update_action_item(item_id, is_done=payload.is_done)
        if updated is None:
            raise HTTPException(status_code=404, detail="Action item not found")
        return updated

    @app.post("/api/meetings/{meeting_id}/follow-up")
    async def generate_follow_up(
        meeting_id: str, payload: FollowUpRequest
    ) -> dict[str, Any]:
        database: Database = app.state.db
        meeting = database.get_meeting(meeting_id)
        if meeting is None:
            raise HTTPException(status_code=404, detail="Meeting not found")
        llm = app.state.llm
        if llm is None:
            raise HTTPException(
                status_code=503,
                detail="SMALL_API_KEY is not configured: follow-up generation is disabled",
            )
        segments = database.get_segments(meeting_id)
        transcript_text = _format_transcript_text(segments)
        notes = _serialize_ai_notes(database.get_ai_notes(meeting_id)) or {}
        try:
            text = await asyncio.to_thread(
                llm.generate_follow_up,
                transcript_text,
                summary=notes.get("summary"),
                action_items=notes.get("action_items"),
                fmt=payload.format,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Follow-up generation failed: %s", type(exc).__name__)
            raise HTTPException(
                status_code=502, detail="Follow-up AI request failed"
            ) from exc
        return {
            "meeting_id": meeting_id,
            "format": payload.format,
            "text": text,
        }

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------

    def _serialize_settings(cfg: Settings) -> dict[str, Any]:
        return {
            "callscribe_data_dir": str(cfg.callscribe_data_dir),
            "audio_retention_days": cfg.audio_retention_days,
            "whisper_model": cfg.whisper_model,
            "whisper_language": cfg.whisper_language,
            "whisper_initial_prompt": cfg.whisper_initial_prompt,
            "stt_provider": cfg.stt_provider,
            "parakeet_model": cfg.parakeet_model,
            "groq_stt_model": cfg.groq_stt_model,
            "groq_api_key_configured": cfg.has_groq_api_key,
            "groq_api_key_masked": mask_api_key(cfg.groq_api_key),
            "small_base_url": cfg.small_base_url,
            "small_primary_model": cfg.small_primary_model,
            "small_fallback_model": cfg.small_fallback_model,
            "small_api_key_configured": cfg.has_small_api_key,
            "small_api_key_masked": mask_api_key(cfg.small_api_key),
        }

    @app.get("/api/settings")
    async def get_app_settings() -> dict[str, Any]:
        return _serialize_settings(app.state.settings)

    @app.patch("/api/settings")
    async def patch_app_settings(payload: UpdateSettingsRequest) -> dict[str, Any]:
        cfg: Settings = app.state.settings
        env_updates: dict[str, str] = {}

        if payload.callscribe_data_dir is not None:
            raw_dir = payload.callscribe_data_dir.strip()
            if raw_dir:
                expanded = Path(raw_dir).expanduser()
                expanded.mkdir(parents=True, exist_ok=True)
                cfg.callscribe_data_dir = expanded
                app.state.data_dir = expanded
                env_updates["CALLSCRIBE_DATA_DIR"] = raw_dir

        if payload.audio_retention_days is not None:
            cfg.audio_retention_days = payload.audio_retention_days
            env_updates["AUDIO_RETENTION_DAYS"] = str(payload.audio_retention_days)

        if payload.whisper_model is not None and payload.whisper_model.strip():
            cfg.whisper_model = payload.whisper_model.strip()
            env_updates["WHISPER_MODEL"] = cfg.whisper_model
            if hasattr(app.state.transcriber, "model"):
                app.state.transcriber.model = cfg.whisper_model

        if payload.whisper_language is not None and payload.whisper_language.strip():
            lang_val = payload.whisper_language.strip().lower()
            cfg.whisper_language = lang_val
            env_updates["WHISPER_LANGUAGE"] = lang_val
            if hasattr(app.state.transcriber, "language"):
                app.state.transcriber.language = None if lang_val == "auto" else lang_val

        if payload.whisper_initial_prompt is not None:
            cfg.whisper_initial_prompt = payload.whisper_initial_prompt.strip()
            env_updates["WHISPER_INITIAL_PROMPT"] = cfg.whisper_initial_prompt
            if hasattr(app.state.transcriber, "initial_prompt"):
                app.state.transcriber.initial_prompt = cfg.whisper_initial_prompt

        if payload.stt_provider is not None and payload.stt_provider.strip():
            prov = payload.stt_provider.strip().lower()
            if prov in ("local", "parakeet", "groq"):
                cfg.stt_provider = prov
                env_updates["STT_PROVIDER"] = prov
                if hasattr(app.state.transcriber, "stt_provider"):
                    app.state.transcriber.stt_provider = prov

        if payload.parakeet_model is not None and payload.parakeet_model.strip():
            cfg.parakeet_model = payload.parakeet_model.strip()
            env_updates["PARAKEET_MODEL"] = cfg.parakeet_model
            if hasattr(app.state.transcriber, "parakeet_model"):
                app.state.transcriber.parakeet_model = cfg.parakeet_model

        if payload.groq_stt_model is not None and payload.groq_stt_model.strip():
            cfg.groq_stt_model = payload.groq_stt_model.strip()
            env_updates["GROQ_STT_MODEL"] = cfg.groq_stt_model
            if hasattr(app.state.transcriber, "groq_model"):
                app.state.transcriber.groq_model = cfg.groq_stt_model

        if payload.groq_api_key is not None:
            cleaned_groq = payload.groq_api_key.strip()
            if cleaned_groq:
                cfg.groq_api_key = cleaned_groq
                env_updates["GROQ_API_KEY"] = cleaned_groq
                if hasattr(app.state.transcriber, "groq_api_key"):
                    app.state.transcriber.groq_api_key = cleaned_groq

        llm_changed = False
        if payload.small_base_url is not None and payload.small_base_url.strip():
            cfg.small_base_url = payload.small_base_url.strip()
            env_updates["SMALL_BASE_URL"] = cfg.small_base_url
            llm_changed = True
        if payload.small_primary_model is not None and payload.small_primary_model.strip():
            cfg.small_primary_model = payload.small_primary_model.strip()
            env_updates["SMALL_PRIMARY_MODEL"] = cfg.small_primary_model
            llm_changed = True
        if payload.small_fallback_model is not None and payload.small_fallback_model.strip():
            cfg.small_fallback_model = payload.small_fallback_model.strip()
            env_updates["SMALL_FALLBACK_MODEL"] = cfg.small_fallback_model
            llm_changed = True
        if payload.small_api_key is not None:
            cleaned_key = payload.small_api_key.strip()
            if cleaned_key:
                cfg.small_api_key = cleaned_key
                env_updates["SMALL_API_KEY"] = cleaned_key
                llm_changed = True

        if env_updates:
            update_env_file(app.state.env_path, env_updates)
            get_settings.cache_clear()

        if llm_changed:
            if cfg.has_small_api_key:
                try:
                    app.state.llm = SmallAIClient(
                        api_key=cfg.small_api_key,
                        base_url=cfg.small_base_url,
                        primary_model=cfg.small_primary_model,
                        fallback_model=cfg.small_fallback_model,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Failed to reload SmallAIClient: %s", type(exc).__name__)
                    app.state.llm = None
            else:
                app.state.llm = None

        return _serialize_settings(cfg)

    # ------------------------------------------------------------------
    # Proactive hint, stats & local backup
    # ------------------------------------------------------------------

    @app.post("/api/meetings/{meeting_id}/proactive-hint")
    async def proactive_hint(meeting_id: str) -> dict[str, Any]:
        database: Database = app.state.db
        if database.get_meeting(meeting_id) is None:
            raise HTTPException(status_code=404, detail="Meeting not found")
        llm = app.state.llm
        if llm is None or not hasattr(llm, "proactive_hint"):
            return {"meeting_id": meeting_id, "hint": None}
        segments = database.get_segments(meeting_id)
        if not segments:
            return {"meeting_id": meeting_id, "hint": None}
        tail = _format_transcript_text(segments[-15:])
        try:
            hint = await asyncio.to_thread(llm.proactive_hint, tail)
        except Exception:  # noqa: BLE001 - proactive hints are best-effort
            hint = None
        return {"meeting_id": meeting_id, "hint": hint}

    @app.get("/api/stats")
    async def get_stats() -> dict[str, Any]:
        database: Database = app.state.db
        return database.get_stats()

    @app.post("/api/backup")
    async def create_backup() -> dict[str, Any]:
        data_dir: Path = app.state.data_dir
        backups_dir = data_dir / "backups"
        backups_dir.mkdir(parents=True, exist_ok=True)
        stamp = _utc_now().strftime("%Y%m%d-%H%M%S")
        zip_path = backups_dir / f"callscribe-backup-{stamp}.zip"

        def _build_zip() -> int:
            count = 0
            with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                db_file = data_dir / "callscribe.db"
                if db_file.is_file():
                    zf.write(db_file, arcname="callscribe.db")
                    count += 1
                for md_file in sorted(data_dir.glob("*.md")):
                    zf.write(md_file, arcname=md_file.name)
                    count += 1
            return count

        files_count = await asyncio.to_thread(_build_zip)
        return {
            "backup_path": str(zip_path),
            "files_count": files_count,
            "size_bytes": zip_path.stat().st_size if zip_path.is_file() else 0,
        }

    # ------------------------------------------------------------------
    # Pass 2 high-accuracy retranscribe
    # ------------------------------------------------------------------

    def _decode_audio_channels(src_path: Path) -> dict[str, bytes]:
        if src_path.suffix.lower() == ".wav":
            try:
                with wave.open(str(src_path), "rb") as wf:
                    if wf.getsampwidth() == 2 and wf.getframerate() == 16000:
                        raw = wf.readframes(wf.getnframes())
                        ch = wf.getnchannels()
                        if ch == 1:
                            return {"mic": raw}
                        if ch == 2:
                            import numpy as np  # noqa: PLC0415

                            arr = np.frombuffer(raw, dtype="<i2").reshape(-1, 2)
                            return {
                                "mic": arr[:, 0].tobytes(),
                                "system": arr[:, 1].tobytes(),
                            }
            except wave.Error:
                pass
        ffmpeg_bin = _find_ffmpeg()
        if not ffmpeg_bin:
            raise RuntimeError("ffmpeg is required to retranscribe compressed audio")
        probe = subprocess.run(
            [
                ffmpeg_bin,
                "-i",
                str(src_path),
                "-f",
                "s16le",
                "-ar",
                "16000",
                "pipe:1",
            ],
            capture_output=True,
            check=False,
        )
        if probe.returncode != 0 or not probe.stdout:
            raise RuntimeError("ffmpeg failed to decode audio")
        stderr_txt = probe.stderr.decode("utf-8", "ignore")
        is_stereo = "stereo" in stderr_txt.lower() or "2 channels" in stderr_txt.lower()
        if is_stereo:
            import numpy as np  # noqa: PLC0415

            arr = np.frombuffer(probe.stdout, dtype="<i2")
            even = (arr.size // 2) * 2
            arr2 = arr[:even].reshape(-1, 2)
            return {"mic": arr2[:, 0].tobytes(), "system": arr2[:, 1].tobytes()}
        return {"mic": probe.stdout}

    async def _retranscribe_from_audio(meeting_id: str, audio_path: Path) -> int:
        database: Database = app.state.db
        cfg: Settings = app.state.settings
        transcriber_obj = app.state.transcriber

        channel_pcm = await asyncio.to_thread(_decode_audio_channels, audio_path)
        use_silero = getattr(transcriber_obj, "transcribe_fn", None) is None
        processor = DualChannelAudioProcessor(
            use_silero=use_silero,
            pre_speech_ms=300 if use_silero else 0,
            silence_ms=1100,
            max_utterance_ms=25000,
            min_utterance_ms=450 if use_silero else 0,
        )
        chunk_size = 16000 * 2
        utterances: list[Any] = []
        for ch_name, pcm_bytes in channel_pcm.items():
            for offset in range(0, len(pcm_bytes), chunk_size):
                utterances.extend(
                    processor.process_chunk(ch_name, pcm_bytes[offset : offset + chunk_size])
                )
            utterances.extend(processor.flush_channel(ch_name))
        utterances.sort(key=lambda u: (u.start_ms, u.end_ms, u.channel))

        echo_sup = EchoSuppressor()
        diarizer = SpeakerDiarizer()
        new_segments: list[dict[str, Any]] = []
        for utt in utterances:
            res = await _transcribe_utterance(utt, transcriber_obj)
            if res is None:
                continue
            text = (getattr(res, "text", "") or "").strip()
            if not text:
                continue
            speaker = utt.speaker
            if utt.channel == "system":
                speaker = diarizer.identify(utt.pcm16, default_label=utt.speaker)
                echo_sup.record_system(text, utt.start_ms, utt.end_ms)
            elif utt.channel == "mic" and echo_sup.is_echo(text, utt.start_ms, utt.end_ms):
                continue
            new_segments.append(
                {
                    "speaker": speaker,
                    "channel": utt.channel,
                    "start_ms": utt.start_ms,
                    "end_ms": utt.end_ms,
                    "raw_text": text,
                    "clean_text": None,
                    "language": getattr(res, "language", None),
                }
            )

        saved_segments = database.replace_meeting_segments(meeting_id, new_segments)
        llm = app.state.llm
        if llm is not None and saved_segments:
            try:
                cleanup_res = await asyncio.to_thread(llm.clean_transcript, saved_segments)
                valid_ids = {s["id"] for s in saved_segments}
                for seg_id, clean_text in _extract_cleanup_segments(cleanup_res):
                    if seg_id in valid_ids and clean_text:
                        database.set_segment_clean_text(seg_id, clean_text)
                saved_segments = database.get_segments(meeting_id)
            except Exception:  # noqa: BLE001
                pass

            transcript_text = _format_transcript_text(saved_segments)
            if transcript_text.strip():
                try:
                    sum_res = await asyncio.to_thread(llm.summarize_meeting, transcript_text)
                    sum_payload = _extract_summary(sum_res)
                    entities_dict: dict[str, Any] | None = None
                    if hasattr(llm, "extract_entities"):
                        try:
                            ent_res = await asyncio.to_thread(llm.extract_entities, transcript_text)
                            entities_dict = (
                                ent_res.model_dump()
                                if hasattr(ent_res, "model_dump")
                                else dict(ent_res)
                            )
                        except Exception:  # noqa: BLE001
                            entities_dict = None
                    database.save_ai_notes(
                        meeting_id,
                        summary=sum_payload["summary"],
                        decisions=sum_payload["decisions"],
                        action_items=sum_payload["action_items"],
                        entities=entities_dict,
                        model_used=getattr(llm, "primary_model", None) or cfg.small_primary_model,
                    )
                except Exception:  # noqa: BLE001
                    pass

        _reexport_meeting(meeting_id)
        await _embed_meeting_segments(meeting_id, saved_segments)
        return len(saved_segments)

    async def _run_pass2_background(meeting_id: str, audio_path: Path) -> None:
        try:
            await _retranscribe_from_audio(meeting_id, audio_path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Background Pass 2 failed for %s: %s", meeting_id, type(exc).__name__)

    @app.post("/api/meetings/{meeting_id}/retranscribe")
    async def retranscribe_meeting(meeting_id: str) -> dict[str, Any]:
        database: Database = app.state.db
        meeting = database.get_meeting(meeting_id)
        if meeting is None:
            raise HTTPException(status_code=404, detail="Meeting not found")
        raw_audio = meeting.get("audio_path")
        if not isinstance(raw_audio, str) or not raw_audio.strip():
            raise HTTPException(status_code=404, detail="Audio file not available")
        audio_path = Path(raw_audio).expanduser()
        if not audio_path.is_file():
            raise HTTPException(status_code=404, detail="Audio file not found on disk")
        count = await _retranscribe_from_audio(meeting_id, audio_path)
        return {"meeting_id": meeting_id, "status": "ready", "segments_count": count}

    return app


app = create_app()


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    settings_obj = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings_obj.callscribe_host,
        port=settings_obj.callscribe_port,
    )
