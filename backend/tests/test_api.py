"""API tests for Wave 2 FastAPI + WebSocket backend."""

from __future__ import annotations

import base64
import json
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings  # noqa: E402
from app.db import Database  # noqa: E402
from app.llm_client import ActionItem, CleanedSegment, MeetingSummaryResult, TranscriptCleanupResult  # noqa: E402
from app.main import create_app  # noqa: E402
from app.stt import Transcriber, make_silence_pcm16, make_tone_pcm16  # noqa: E402

SPEECH = make_tone_pcm16(600, amplitude=8000)
SILENCE = make_silence_pcm16(800)


class FakeLLM:
    primary_model = "fake/deepseek-latest"

    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    def clean_transcript(self, segments: list[dict]) -> TranscriptCleanupResult:
        self.calls.append(("clean", segments))
        return TranscriptCleanupResult(
            segments=[
                CleanedSegment(
                    id=seg["id"],
                    clean_text=seg["raw_text"].replace("эээ ", "").strip(),
                )
                for seg in segments
            ]
        )

    def summarize_meeting(self, transcript_text: str) -> MeetingSummaryResult:
        self.calls.append(("summary", transcript_text))
        return MeetingSummaryResult(
            title="Релиз API",
            summary="Обсудили релиз API и сроки.",
            decisions=["Релиз в пятницу"],
            action_items=[
                ActionItem(owner="Вы", task="Подготовить релиз", deadline="2026-12-20")
            ],
        )

    def live_ask(self, transcript_tail: str, mode: str, custom_prompt: str | None = None) -> str:
        self.calls.append(("live", (transcript_tail, mode, custom_prompt)))
        return f"Ответ на {mode}"

    def rag_answer(self, question: str, context_chunks: list[dict]) -> str:
        self.calls.append(("rag", (question, context_chunks)))
        return "Релиз запланирован на пятницу [1]."

    def embed_texts(self, texts: list[str], model: str = "text-embedding-3-small") -> list[list[float]]:
        vectors: list[list[float]] = []
        for t in texts:
            if "несуществующее" in t.lower():
                vectors.append([0.0, 0.0, 1.0])
            else:
                vectors.append([1.0, 0.0, 0.0])
        return vectors

    def generate_follow_up(
        self,
        transcript: str,
        *,
        summary: str | None = None,
        action_items: list[dict] | None = None,
        fmt: str = "telegram",
    ) -> str:
        return f"Follow-up ({fmt}): {summary or 'Итоги'}"

    def proactive_hint(self, transcript_tail: str) -> str | None:
        return "Уточните точный бюджет и дату релиза."

    def extract_entities(self, transcript_text: str) -> dict[str, list[str]]:
        return {
            "deadlines": ["пятница"],
            "budgets": ["500 000 тг"],
            "people": ["Айдос"],
            "links_services": ["ai.skiftrade.kz"],
        }


def make_transcriber(texts: list[str] | None = None) -> Transcriber:
    queue = list(texts or ["эээ Привет API релиз"])
    calls: list[float] = []

    def fake_transcribe(audio, path_or_hf_repo=None, initial_prompt=None, language=None):
        calls.append(float(len(audio)))
        text = queue.pop(0) if queue else "Реплика"
        return {"text": text, "language": "ru"}

    transcriber = Transcriber(
        model="test-whisper",
        initial_prompt="IT, API, релиз",
        transcribe_fn=fake_transcribe,
    )
    transcriber.calls = calls  # type: ignore[attr-defined]
    return transcriber


def fake_converter(wav_path: Path, m4a_path: Path) -> Path:
    assert Path(wav_path).exists()
    m4a_path.parent.mkdir(parents=True, exist_ok=True)
    m4a_path.write_bytes(b"fake-m4a-data")
    return m4a_path


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    data: dict[str, Any] = {
        "small_api_key": "",
        "callscribe_data_dir": tmp_path,
        "audio_retention_days": 30,
        "whisper_model": "test-whisper",
    }
    data.update(overrides)
    return Settings(_env_file=None, **data)


def start_meeting(client: TestClient, **body: Any) -> str:
    response = client.post("/api/meetings/start", json=body or {"app_source": "zoom"})
    assert response.status_code == 200, response.text
    payload = response.json()
    assert "meeting_id" in payload
    return payload["meeting_id"]


def ws_binary(channel: str, pcm: bytes) -> bytes:
    prefix = b"\x01" if channel == "mic" else b"\x02"
    return prefix + pcm


def ws_json(channel: str, pcm: bytes) -> str:
    return json.dumps(
        {"channel": channel, "pcm16_b64": base64.b64encode(pcm).decode("ascii")}
    )


# ---------------------------------------------------------------------------
# Health / CRUD
# ---------------------------------------------------------------------------


def test_health_reports_stt_and_disabled_llm(tmp_path: Path) -> None:
    app = create_app(
        settings=make_settings(tmp_path),
        transcriber=make_transcriber(),
    )
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["llm_available"] is False
        assert data["llm"]["configured"] is False
        assert data["stt"]["model"] == "test-whisper"
        assert data["stt"]["available"] is True
        assert client.app.state.llm is None
        assert client.app.state.transcriber.model_loaded is False


def test_start_list_get_delete_meeting(tmp_path: Path) -> None:
    app = create_app(settings=make_settings(tmp_path), transcriber=make_transcriber())
    with TestClient(app) as client:
        meeting_id = start_meeting(client, app_source="zoom", title="Тестовый созвон")

        listed = client.get("/api/meetings").json()
        assert any(m["id"] == meeting_id for m in listed)

        detail_resp = client.get(f"/api/meetings/{meeting_id}")
        assert detail_resp.status_code == 200
        detail = detail_resp.json()
        assert detail["id"] == meeting_id
        assert detail["title"] == "Тестовый созвон"
        assert detail["app_source"] == "zoom"
        assert detail["status"] == "recording"
        assert detail["segments"] == []
        assert detail["ai_notes"] is None
        assert detail["meeting"]["id"] == meeting_id

        deleted = client.delete(f"/api/meetings/{meeting_id}")
        assert deleted.status_code == 200
        assert deleted.json()["deleted"] is True
        assert client.get(f"/api/meetings/{meeting_id}").status_code == 404
        assert client.delete(f"/api/meetings/{meeting_id}").status_code == 404


# ---------------------------------------------------------------------------
# WebSocket audio -> transcripts
# ---------------------------------------------------------------------------


def test_websocket_binary_mic_and_json_system_transcripts(tmp_path: Path) -> None:
    transcriber = make_transcriber(["Привет из микрофона", "Ответ собеседника"])
    app = create_app(
        settings=make_settings(tmp_path),
        transcriber=transcriber,
        audio_converter=fake_converter,
    )
    with TestClient(app) as client:
        meeting_id = start_meeting(client)
        with client.websocket_connect(f"/ws/audio/{meeting_id}") as ws:
            ws.send_bytes(ws_binary("mic", SPEECH))
            ws.send_bytes(ws_binary("mic", SILENCE))
            event = ws.receive_json()
            assert event["type"] == "transcript"
            assert event["speaker"] == "Вы"
            assert event["channel"] == "mic"
            assert event["text"] == "Привет из микрофона"
            assert event["is_final"] is True
            assert isinstance(event["segment_id"], int)
            assert event["start_ms"] == 0
            assert 550 <= event["end_ms"] <= 650

            ws.send_text(ws_json("system", SPEECH))
            ws.send_bytes(ws_binary("system", SILENCE))
            event2 = ws.receive_json()
            assert event2["type"] == "transcript"
            assert event2["speaker"] == "Собеседник"
            assert event2["channel"] == "system"
            assert event2["text"] == "Ответ собеседника"
            assert event2["is_final"] is True

        detail = client.get(f"/api/meetings/{meeting_id}").json()
        assert len(detail["segments"]) == 2
        assert {s["speaker"] for s in detail["segments"]} == {"Вы", "Собеседник"}
        assert {s["raw_text"] for s in detail["segments"]} == {
            "Привет из микрофона",
            "Ответ собеседника",
        }

        raw_mic = tmp_path / "raw_audio" / meeting_id / "mic.pcm"
        raw_system = tmp_path / "raw_audio" / meeting_id / "system.pcm"
        assert raw_mic.exists() and raw_mic.stat().st_size > 0
        assert raw_system.exists() and raw_system.stat().st_size > 0


def test_websocket_error_frames_and_unknown_meeting(tmp_path: Path) -> None:
    app = create_app(settings=make_settings(tmp_path), transcriber=make_transcriber())
    with TestClient(app) as client:
        meeting_id = start_meeting(client)
        with client.websocket_connect(f"/ws/audio/{meeting_id}") as ws:
            ws.send_bytes(b"\x09\x00\x00")
            err = ws.receive_json()
            assert err["type"] == "error"

            ws.send_text("not-json")
            err2 = ws.receive_json()
            assert err2["type"] == "error"

            ws.send_text(json.dumps({"channel": "mic", "pcm16_b64": "***"}))
            err3 = ws.receive_json()
            assert err3["type"] == "error"

        with client.websocket_connect("/ws/audio/missing-meeting") as ws:
            err4 = ws.receive_json()
            assert err4["type"] == "error"


# ---------------------------------------------------------------------------
# Full cycle with LLM: start -> ws -> live-ask -> stop -> export -> search
# ---------------------------------------------------------------------------


def test_full_cycle_with_llm(tmp_path: Path) -> None:
    llm = FakeLLM()
    transcriber = make_transcriber(
        ["эээ Привет API релиз", "Давайте обсудим релиз в пятницу"]
    )
    app = create_app(
        settings=make_settings(tmp_path),
        llm_client=llm,
        transcriber=transcriber,
        audio_converter=fake_converter,
    )
    with TestClient(app) as client:
        meeting_id = start_meeting(client, app_source="google-meet")

        with client.websocket_connect(f"/ws/audio/{meeting_id}") as ws:
            ws.send_bytes(ws_binary("mic", SPEECH))
            ws.send_bytes(ws_binary("mic", SILENCE))
            first = ws.receive_json()
            assert first["speaker"] == "Вы"

            ws.send_bytes(ws_binary("system", SPEECH))
            ws.send_bytes(ws_binary("system", SILENCE))
            second = ws.receive_json()
            assert second["speaker"] == "Собеседник"

        # Live ask modes
        live = client.post(
            f"/api/meetings/{meeting_id}/live-ask", json={"mode": "missed"}
        )
        assert live.status_code == 200
        live_data = live.json()
        assert live_data["answer"] == "Ответ на missed"
        live_call = [c for c in llm.calls if c[0] == "live"][-1][1]
        tail, mode, prompt = live_call
        assert mode == "missed" and prompt is None
        assert "Вы: эээ Привет API релиз" in tail
        assert "Собеседник: Давайте обсудим релиз в пятницу" in tail

        custom_missing = client.post(
            f"/api/meetings/{meeting_id}/live-ask", json={"mode": "custom"}
        )
        assert custom_missing.status_code == 400
        custom = client.post(
            f"/api/meetings/{meeting_id}/live-ask",
            json={"mode": "custom", "prompt": "Какой срок релиза?"},
        )
        assert custom.status_code == 200
        assert custom.json()["answer"] == "Ответ на custom"

        # Stop: cleanup + summary + markdown + audio conversion
        stopped = client.post(f"/api/meetings/{meeting_id}/stop")
        assert stopped.status_code == 200, stopped.text
        stop_data = stopped.json()
        assert stop_data["status"] == "ready"
        assert stop_data["summary"] == "Обсудили релиз API и сроки."
        assert stop_data["decisions"] == ["Релиз в пятницу"]
        assert stop_data["action_items"][0]["task"] == "Подготовить релиз"

        audio_path = Path(stop_data["audio_path"])
        assert audio_path.exists()
        assert audio_path.suffix == ".m4a"
        assert audio_path.read_bytes() == b"fake-m4a-data"

        markdown_path = Path(stop_data["markdown_path"])
        assert markdown_path.exists()
        md = markdown_path.read_text(encoding="utf-8")
        assert "# Релиз API" in md
        assert "Обсудили релиз API и сроки." in md
        assert "- Релиз в пятницу" in md
        assert "- [ ] Подготовить релиз — @Вы (до 2026-12-20)" in md
        assert "**Вы**: Привет API релиз" in md
        assert "эээ" not in md
        assert "**Собеседник**: Давайте обсудим релиз в пятницу" in md

        detail = client.get(f"/api/meetings/{meeting_id}").json()
        assert detail["status"] == "ready"
        assert detail["title"] == "Релиз API"
        assert detail["markdown_path"] == str(markdown_path)
        assert detail["audio_path"] == str(audio_path)
        assert len(detail["segments"]) == 2
        assert detail["segments"][0]["clean_text"] == "Привет API релиз"
        assert detail["ai_notes"]["summary"] == "Обсудили релиз API и сроки."
        assert detail["ai_notes"]["decisions"] == ["Релиз в пятницу"]
        assert detail["ai_notes"]["action_items"][0]["owner"] == "Вы"

        assert any(c[0] == "clean" for c in llm.calls)
        assert any(c[0] == "summary" for c in llm.calls)

        # Search chat with LLM RAG
        search = client.post("/api/search-chat", json={"query": "релиз"})
        assert search.status_code == 200, search.text
        search_data = search.json()
        assert search_data["llm_used"] is True
        assert search_data["answer"] == "Релиз запланирован на пятницу [1]."
        assert len(search_data["hits"]) >= 1
        assert len(search_data["sources"]) >= 1
        assert search_data["sources"][0]["meeting_id"] == meeting_id
        assert search_data["sources"][0]["meeting_title"] == "Релиз API"
        rag_call = [c for c in llm.calls if c[0] == "rag"][-1][1]
        assert rag_call[0] == "релиз"
        assert rag_call[1] and rag_call[1][0]["text"]

        # Search filtered to another meeting returns no hits
        other_id = start_meeting(client, title="Другая встреча")
        filtered = client.post(
            "/api/search-chat", json={"query": "релиз", "meeting_id": other_id}
        )
        assert filtered.status_code == 200
        assert filtered.json()["hits"] == []

        # Non-matching query without chunks still invokes rag_answer with empty context
        empty = client.post("/api/search-chat", json={"query": "несуществующееслово"})
        assert empty.status_code == 200
        assert empty.json()["hits"] == []


def test_live_ask_without_llm_returns_503_and_search_returns_raw_hits(
    tmp_path: Path,
) -> None:
    transcriber = make_transcriber(["Обсудим релиз в пятницу"])
    app = create_app(
        settings=make_settings(tmp_path),
        transcriber=transcriber,
        audio_converter=fake_converter,
    )
    with TestClient(app) as client:
        meeting_id = start_meeting(client)
        with client.websocket_connect(f"/ws/audio/{meeting_id}") as ws:
            ws.send_bytes(ws_binary("mic", SPEECH))
            ws.send_bytes(ws_binary("mic", SILENCE))
            assert ws.receive_json()["type"] == "transcript"

        live = client.post(
            f"/api/meetings/{meeting_id}/live-ask", json={"mode": "suggest"}
        )
        assert live.status_code == 503
        assert "SMALL_API_KEY" in live.json()["detail"]

        search = client.post("/api/search-chat", json={"query": "релиз"})
        assert search.status_code == 200
        data = search.json()
        assert data["llm_used"] is False
        assert data["answer"] is None
        assert len(data["hits"]) == 1
        assert data["hits"][0]["meeting_id"] == meeting_id
        assert data["sources"][0]["text"] == "Обсудим релиз в пятницу"

        # Stop works without LLM and still exports Markdown
        stopped = client.post(f"/api/meetings/{meeting_id}/stop")
        assert stopped.status_code == 200
        stop_data = stopped.json()
        assert stop_data["status"] == "ready"
        assert stop_data["summary"] is None
        markdown_path = Path(stop_data["markdown_path"])
        assert markdown_path.exists()
        md = markdown_path.read_text(encoding="utf-8")
        assert "## Summary" in md
        assert "**Вы**: Обсудим релиз в пятницу" in md
        assert "## Action Items" in md


def test_stop_flushes_pending_utterance_and_retention_zero_deletes_audio(
    tmp_path: Path,
) -> None:
    transcriber = make_transcriber(["Незавершённая фраза"])
    app = create_app(
        settings=make_settings(tmp_path, audio_retention_days=0),
        transcriber=transcriber,
        audio_converter=fake_converter,
    )
    with TestClient(app) as client:
        meeting_id = start_meeting(client, title="Ручной заголовок")
        with client.websocket_connect(f"/ws/audio/{meeting_id}") as ws:
            ws.send_bytes(ws_binary("mic", SPEECH))
            # No silence frame: utterance stays pending until stop flushes it.

        stopped = client.post(f"/api/meetings/{meeting_id}/stop")
        assert stopped.status_code == 200
        data = stopped.json()
        assert len(data["segments"]) == 1
        assert data["segments"][0]["raw_text"] == "Незавершённая фраза"
        assert data["audio_path"] is None
        assert not list((tmp_path / "audio").glob("*.m4a"))
        detail = client.get(f"/api/meetings/{meeting_id}").json()
        # User-provided title is preserved (summary mocked absent without LLM).
        assert detail["title"] == "Ручной заголовок"
        assert detail["status"] == "ready"


def test_live_ask_filters_by_recent_minutes(tmp_path: Path) -> None:
    llm = FakeLLM()
    app = create_app(
        settings=make_settings(tmp_path),
        llm_client=llm,
        transcriber=make_transcriber(),
    )
    with TestClient(app) as client:
        meeting_id = start_meeting(client)
        db = client.app.state.db
        db.add_segment(meeting_id, "Вы", "mic", 0, 1000, "старая тема")
        db.add_segment(meeting_id, "Собеседник", "system", 600_000, 601_000, "новая тема")

        response = client.post(
            f"/api/meetings/{meeting_id}/live-ask",
            json={"mode": "missed", "minutes": 1},
        )
        assert response.status_code == 200
        tail = [c for c in llm.calls if c[0] == "live"][-1][1][0]
        assert "новая тема" in tail
        assert "старая тема" not in tail
        assert "[10:00]" in tail

        # Unknown meeting -> 404
        assert (
            client.post(
                "/api/meetings/missing/live-ask", json={"mode": "missed"}
            ).status_code
            == 404
        )
        # Invalid mode -> 422
        assert (
            client.post(
                f"/api/meetings/{meeting_id}/live-ask", json={"mode": "other"}
            ).status_code
            == 422
        )


def test_search_chat_unknown_meeting_returns_404(tmp_path: Path) -> None:
    app = create_app(settings=make_settings(tmp_path), transcriber=make_transcriber())
    with TestClient(app) as client:
        response = client.post(
            "/api/search-chat", json={"query": "релиз", "meeting_id": "missing"}
        )
        assert response.status_code == 404


# ---------------------------------------------------------------------------
# Regression tests for review findings
# ---------------------------------------------------------------------------


def test_websocket_rejects_non_recording_and_stopped_sessions(tmp_path: Path) -> None:
    app = create_app(
        settings=make_settings(tmp_path),
        transcriber=make_transcriber(),
        audio_converter=fake_converter,
    )
    with TestClient(app) as client:
        # Meeting already stopped -> status is ready, WS must be rejected.
        ready_id = start_meeting(client)
        assert client.post(f"/api/meetings/{ready_id}/stop").status_code == 200
        with client.websocket_connect(f"/ws/audio/{ready_id}") as ws:
            with pytest.raises(WebSocketDisconnect) as exc_info:
                ws.receive_json()
        assert exc_info.value.code in (1008, 4009)

        # Recording meeting whose session is marked stopped -> also rejected.
        stopping_id = start_meeting(client)
        session = client.app.state.sessions[stopping_id]
        session.stopped = True
        with client.websocket_connect(f"/ws/audio/{stopping_id}") as ws:
            with pytest.raises(WebSocketDisconnect) as exc_info:
                ws.receive_json()
        assert exc_info.value.code in (1008, 4009)


def test_stop_meeting_rejects_repeated_stop_with_409(tmp_path: Path) -> None:
    app = create_app(
        settings=make_settings(tmp_path),
        transcriber=make_transcriber(),
        audio_converter=fake_converter,
    )
    with TestClient(app) as client:
        meeting_id = start_meeting(client)
        first = client.post(f"/api/meetings/{meeting_id}/stop")
        assert first.status_code == 200
        assert first.json()["status"] == "ready"

        second = client.post(f"/api/meetings/{meeting_id}/stop")
        assert second.status_code == 409
        detail = client.get(f"/api/meetings/{meeting_id}").json()
        assert detail["status"] == "ready"


def test_lifespan_recovers_meetings_stuck_in_processing(tmp_path: Path) -> None:
    db = Database(tmp_path / "callscribe.db")
    db.init_db()
    stuck = db.create_meeting(title="Зависший созвон", status="processing")
    app = create_app(
        settings=make_settings(tmp_path),
        db=db,
        transcriber=make_transcriber(),
    )
    with TestClient(app) as client:
        detail = client.get(f"/api/meetings/{stuck['id']}").json()
        assert detail["status"] == "error"


def test_stopped_session_ignores_audio_chunks(tmp_path: Path) -> None:
    app = create_app(
        settings=make_settings(tmp_path),
        transcriber=make_transcriber(),
        audio_converter=fake_converter,
    )
    with TestClient(app) as client:
        meeting_id = start_meeting(client)
        session = client.app.state.sessions[meeting_id]
        with client.websocket_connect(f"/ws/audio/{meeting_id}") as ws:
            session.stopped = True
            ws.send_bytes(ws_binary("mic", SPEECH))
            ws.send_bytes(ws_binary("mic", SILENCE))
            with pytest.raises(WebSocketDisconnect):
                ws.receive_json()

        assert not session.storage.raw_paths["mic"].exists()
        assert client.get(f"/api/meetings/{meeting_id}").json()["segments"] == []


def test_delete_meeting_stops_session_under_lock_and_cleans_raw_audio(
    tmp_path: Path,
) -> None:
    app = create_app(
        settings=make_settings(tmp_path),
        transcriber=make_transcriber(),
        audio_converter=fake_converter,
    )
    with TestClient(app) as client:
        meeting_id = start_meeting(client)
        session = client.app.state.sessions[meeting_id]
        session.storage.append_pcm("mic", SPEECH)
        assert session.storage.raw_paths["mic"].exists()

        response = client.delete(f"/api/meetings/{meeting_id}")
        assert response.status_code == 200
        assert session.stopped is True
        assert not session.storage.raw_dir.exists()


def test_broadcast_removes_dead_websockets_during_stop(tmp_path: Path) -> None:
    transcriber = make_transcriber(["Фраза при остановке"])
    app = create_app(
        settings=make_settings(tmp_path),
        transcriber=transcriber,
        audio_converter=fake_converter,
    )

    class DeadWebSocket:
        async def send_json(self, event: dict[str, Any]) -> None:
            raise RuntimeError("client gone")

    with TestClient(app) as client:
        meeting_id = start_meeting(client)
        with client.websocket_connect(f"/ws/audio/{meeting_id}") as ws:
            ws.send_bytes(ws_binary("mic", SPEECH))
        session = client.app.state.sessions[meeting_id]
        dead = DeadWebSocket()
        session.websockets.append(dead)  # type: ignore[arg-type]

        stopped = client.post(f"/api/meetings/{meeting_id}/stop")
        assert stopped.status_code == 200
        assert dead not in session.websockets


def test_transcription_releases_session_lock_during_inference(
    tmp_path: Path,
) -> None:
    first_entered = threading.Event()
    release_first = threading.Event()
    timed_out = threading.Event()
    call_count = 0

    def blocking_transcribe(
        audio, path_or_hf_repo=None, initial_prompt=None, language=None
    ):
        nonlocal call_count
        index = call_count
        call_count += 1
        if index == 0:
            first_entered.set()
            if not release_first.wait(timeout=5):
                timed_out.set()
            return {"text": "Первая реплика", "language": "ru"}
        return {"text": "Вторая реплика", "language": "ru"}

    def watchdog() -> None:
        if not release_first.wait(timeout=5):
            timed_out.set()
            release_first.set()

    transcriber = Transcriber(transcribe_fn=blocking_transcribe)
    app = create_app(
        settings=make_settings(tmp_path),
        transcriber=transcriber,
        audio_converter=fake_converter,
    )
    timer = threading.Thread(target=watchdog, daemon=True)
    timer.start()
    try:
        with TestClient(app) as client:
            meeting_id = start_meeting(client)
            with client.websocket_connect(f"/ws/audio/{meeting_id}") as ws_mic:
                ws_mic.send_bytes(ws_binary("mic", SPEECH))
                ws_mic.send_bytes(ws_binary("mic", SILENCE))
                assert first_entered.wait(timeout=5)

                with client.websocket_connect(f"/ws/audio/{meeting_id}") as ws_sys:
                    ws_sys.send_bytes(ws_binary("system", SPEECH))
                    ws_sys.send_bytes(ws_binary("system", SILENCE))
                    second = ws_sys.receive_json()
                    assert second["channel"] == "system"
                    assert second["text"] == "Вторая реплика"
                    assert not timed_out.is_set()

                release_first.set()
                first = ws_mic.receive_json()
                assert first["channel"] == "mic"
                assert first["text"] == "Первая реплика"
    finally:
        release_first.set()
        timer.join(timeout=2)


def test_pause_resume_and_echo_suppression(tmp_path: Path) -> None:
    calls = 0

    def echo_transcriber(pcm: bytes, **_: Any) -> dict[str, str]:
        nonlocal calls
        calls += 1
        return {"text": "Давайте проверим релиз на завтра", "language": "ru"}

    app = create_app(
        settings=make_settings(tmp_path),
        transcriber=Transcriber(transcribe_fn=echo_transcriber),
        audio_converter=fake_converter,
    )
    with TestClient(app) as client:
        meeting_id = start_meeting(client)

        pause_resp = client.post(f"/api/meetings/{meeting_id}/pause")
        assert pause_resp.status_code == 200
        assert pause_resp.json()["paused"] is True

        resume_resp = client.post(f"/api/meetings/{meeting_id}/resume")
        assert resume_resp.status_code == 200
        assert resume_resp.json()["paused"] is False

        with client.websocket_connect(f"/ws/audio/{meeting_id}") as ws:
            ws.send_bytes(ws_binary("system", SPEECH))
            ws.send_bytes(ws_binary("system", SILENCE))
            sys_ev = ws.receive_json()
            assert sys_ev["channel"] == "system"

            # Same phrase on mic immediately after should be suppressed as echo
            ws.send_bytes(ws_binary("mic", SPEECH))
            ws.send_bytes(ws_binary("mic", SILENCE))

        stop_resp = client.post(f"/api/meetings/{meeting_id}/stop")
        assert stop_resp.status_code == 200
        segments = stop_resp.json()["segments"]
        assert len(segments) == 1
        assert segments[0]["channel"] == "system"


def test_websocket_emits_partial_transcript_without_persisting_draft(tmp_path: Path) -> None:
    from app.stt import make_tone_pcm16

    def partial_transcriber(pcm: bytes, **_: Any) -> dict[str, str]:
        return {"text": "Сәлем, проверяем частичный вывод", "language": "kk"}

    app = create_app(
        settings=make_settings(tmp_path),
        transcriber=Transcriber(transcribe_fn=partial_transcriber),
        audio_converter=fake_converter,
    )
    long_speech = make_tone_pcm16(1050, amplitude=5000)
    with TestClient(app) as client:
        meeting_id = start_meeting(client)
        with client.websocket_connect(f"/ws/audio/{meeting_id}") as ws:
            ws.send_bytes(ws_binary("mic", long_speech))
            partial_ev = ws.receive_json()
            assert partial_ev["is_final"] is False
            assert partial_ev["segment_id"] is None
            assert "проверяем" in partial_ev["text"]

            ws.send_bytes(ws_binary("mic", SILENCE))
            final_ev = ws.receive_json()
            assert final_ev["is_final"] is True
            assert final_ev["segment_id"] is not None

        detail = client.get(f"/api/meetings/{meeting_id}").json()
        # Only the final segment should be persisted in SQLite
        assert len(detail["segments"]) == 1


def test_edit_title_segment_rename_speaker_audio_and_import(tmp_path: Path) -> None:
    import io
    import wave

    app = create_app(
        settings=make_settings(tmp_path),
        transcriber=make_transcriber(["Первая реплика для импорта"]),
        audio_converter=fake_converter,
    )
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(SPEECH + SILENCE)
    wav_bytes = buf.getvalue()

    with TestClient(app) as client:
        imp_resp = client.post(
            "/api/meetings/import",
            files={"file": ("voice_note.wav", wav_bytes, "audio/wav")},
            data={"title": "Импортированная заметка"},
        )
        assert imp_resp.status_code == 200, imp_resp.text
        meeting_id = imp_resp.json()["meeting_id"]
        assert imp_resp.json()["segments_count"] == 1

        # Audio stream endpoint returns the fake m4a bytes
        audio_resp = client.get(f"/api/meetings/{meeting_id}/audio")
        assert audio_resp.status_code == 200
        assert audio_resp.content == b"fake-m4a-data"

        # Rename meeting title
        patch_title = client.patch(
            f"/api/meetings/{meeting_id}", json={"title": "Обновлённый заголовок"}
        )
        assert patch_title.status_code == 200
        assert patch_title.json()["title"] == "Обновлённый заголовок"

        detail = client.get(f"/api/meetings/{meeting_id}").json()
        seg_id = detail["segments"][0]["id"]

        # Edit segment text
        patch_seg = client.patch(
            f"/api/segments/{seg_id}",
            json={"clean_text": "Исправленный текст реплики"},
        )
        assert patch_seg.status_code == 200
        assert patch_seg.json()["clean_text"] == "Исправленный текст реплики"

        # Rename speaker
        ren_resp = client.post(
            f"/api/meetings/{meeting_id}/speakers/rename",
            json={"old_speaker": "Вы", "new_speaker": "Максим"},
        )
        assert ren_resp.status_code == 200
        assert ren_resp.json()["updated_count"] == 1

        # FTS5 search finds the edited text
        search_resp = client.post(
            "/api/search-chat", json={"query": "Исправленный"}
        )
        assert search_resp.status_code == 200
        assert len(search_resp.json()["hits"]) == 1
        assert search_resp.json()["hits"][0]["speaker"] == "Максим"


def test_action_items_tracker_hybrid_search_and_follow_up(tmp_path: Path) -> None:
    app = create_app(
        settings=make_settings(tmp_path),
        llm_client=FakeLLM(),
        transcriber=make_transcriber(["Нужно подготовить релиз к пятнице"]),
        audio_converter=fake_converter,
    )
    with TestClient(app) as client:
        meeting_id = start_meeting(client)
        with client.websocket_connect(f"/ws/audio/{meeting_id}") as ws:
            ws.send_bytes(ws_binary("mic", SPEECH))
            ws.send_bytes(ws_binary("mic", SILENCE))
            _ = ws.receive_json()

        stop_resp = client.post(f"/api/meetings/{meeting_id}/stop")
        assert stop_resp.status_code == 200

        # Action items tracker lists the item created by FakeLLM
        items = client.get("/api/action-items?only_open=true").json()
        assert len(items) == 1
        assert items[0]["task"] == "Подготовить релиз"
        assert items[0]["is_done"] is False

        # Mark done
        patched = client.patch(
            f"/api/action-items/{items[0]['id']}", json={"is_done": True}
        )
        assert patched.status_code == 200
        assert patched.json()["is_done"] is True
        assert client.get("/api/action-items?only_open=true").json() == []

        # Hybrid search works via embeddings + FTS5
        chat_resp = client.post("/api/search-chat", json={"query": "выкат"})
        assert chat_resp.status_code == 200
        assert len(chat_resp.json()["hits"]) >= 1

        # Follow-up generator
        fu_resp = client.post(
            f"/api/meetings/{meeting_id}/follow-up", json={"format": "slack"}
        )
        assert fu_resp.status_code == 200
        assert "Follow-up (slack)" in fu_resp.json()["text"]


def test_settings_get_patch_masks_api_key_and_persists_env(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("# comment\nSMALL_API_KEY=sk-1234567890abcdef\n", encoding="utf-8")
    cfg = make_settings(tmp_path, small_api_key="sk-1234567890abcdef")
    app = create_app(
        settings=cfg,
        transcriber=make_transcriber(),
        audio_converter=fake_converter,
        env_path=env_file,
    )
    with TestClient(app) as client:
        get_resp = client.get("/api/settings")
        assert get_resp.status_code == 200
        data = get_resp.json()
        assert data["small_api_key_configured"] is True
        assert data["small_api_key_masked"] == "sk-...cdef"
        assert "1234567890ab" not in str(data)

        patch_resp = client.patch(
            "/api/settings",
            json={
                "audio_retention_days": 14,
                "whisper_initial_prompt": "Kubernetes, FastAPI, Астана",
                "small_api_key": "sk-newkey99887766",
            },
        )
        assert patch_resp.status_code == 200
        updated = patch_resp.json()
        assert updated["audio_retention_days"] == 14
        assert updated["whisper_initial_prompt"] == "Kubernetes, FastAPI, Астана"
        assert updated["small_api_key_masked"] == "sk-...7766"

        env_text = env_file.read_text(encoding="utf-8")
        assert "# comment" in env_text
        assert "AUDIO_RETENTION_DAYS=14" in env_text
        assert "WHISPER_INITIAL_PROMPT=Kubernetes, FastAPI, Астана" in env_text
        assert "SMALL_API_KEY=sk-newkey99887766" in env_text


def test_proactive_hint_entities_warmup_stats_and_backup(tmp_path: Path) -> None:
    app = create_app(
        settings=make_settings(tmp_path),
        llm_client=FakeLLM(),
        transcriber=make_transcriber(["Бюджет 500 000 тг до пятницы"]),
        audio_converter=fake_converter,
    )
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert "memory_mb" in health
        assert health["stt"]["model_loading"] is False

        warmup = client.post("/api/stt/warmup")
        assert warmup.status_code == 200
        assert warmup.json()["model_loaded"] is True

        meeting_id = start_meeting(client)
        with client.websocket_connect(f"/ws/audio/{meeting_id}") as ws:
            ws.send_bytes(ws_binary("mic", SPEECH))
            ws.send_bytes(ws_binary("mic", SILENCE))
            _ = ws.receive_json()

        hint = client.post(f"/api/meetings/{meeting_id}/proactive-hint")
        assert hint.status_code == 200
        assert "бюджет" in hint.json()["hint"].lower()

        stop_resp = client.post(f"/api/meetings/{meeting_id}/stop")
        assert stop_resp.status_code == 200

        detail = client.get(f"/api/meetings/{meeting_id}").json()
        assert detail["ai_notes"]["entities"]["budgets"] == ["500 000 тг"]

        stats = client.get("/api/stats").json()
        assert stats["total_meetings"] == 1
        assert stats["mic_share_pct"] == 100.0

        backup = client.post("/api/backup").json()
        assert backup["files_count"] >= 2
        assert Path(backup["backup_path"]).is_file()


def test_retranscribe_endpoint_replaces_segments_from_wav(tmp_path: Path) -> None:
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(SPEECH + SILENCE)
    wav_bytes = buf.getvalue()

    wav_file = tmp_path / "audio" / "sample.wav"
    wav_file.parent.mkdir(parents=True, exist_ok=True)
    wav_file.write_bytes(wav_bytes)

    app = create_app(
        settings=make_settings(tmp_path),
        llm_client=FakeLLM(),
        transcriber=make_transcriber(["Черновик", "Уточнённый второй проход"]),
        audio_converter=fake_converter,
    )
    with TestClient(app) as client:
        meeting_id = start_meeting(client)
        client.app.state.db.update_meeting(
            meeting_id, status="ready", audio_path=str(wav_file)
        )
        resp = client.post(f"/api/meetings/{meeting_id}/retranscribe")
        assert resp.status_code == 200, resp.text
        assert resp.json()["segments_count"] == 1

        detail = client.get(f"/api/meetings/{meeting_id}").json()
        assert len(detail["segments"]) == 1
        assert "Черновик" in detail["segments"][0]["raw_text"]
