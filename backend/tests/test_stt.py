"""Tests for app.stt: VAD, dual-channel processor, Transcriber and audio storage."""

from __future__ import annotations

import io
import os
import sys
import wave
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.stt import (  # noqa: E402
    AudioConversionError,
    AudioSessionStorage,
    DualChannelAudioProcessor,
    EchoSuppressor,
    SpeakerDiarizer,
    Transcriber,
    TranscriberUnavailableError,
    VADConfig,
    build_session_wav_bytes,
    cleanup_expired_audio,
    denoise_pcm16,
    is_whisper_hallucination,
    normalize_pcm16_agc,
    convert_wav_to_m4a,
    make_silence_pcm16,
    make_tone_pcm16,
)


# ---------------------------------------------------------------------------
# VAD / dual-channel streaming
# ---------------------------------------------------------------------------


def test_vad_flushes_utterance_after_silence() -> None:
    processor = DualChannelAudioProcessor(
        silence_ms=600, frame_ms=20, energy_threshold=500
    )
    emitted = []
    # 500 ms of speech split into 100 ms chunks.
    speech = make_tone_pcm16(500, amplitude=8000)
    chunk_bytes = 100 * 16 * 2
    for i in range(0, len(speech), chunk_bytes):
        emitted.extend(processor.process_chunk("mic", speech[i : i + chunk_bytes]))
    assert emitted == []

    # 400 ms silence is not enough to flush yet.
    emitted.extend(processor.process_chunk("mic", make_silence_pcm16(400)))
    assert emitted == []

    # Another 300 ms pushes silence over 600 ms -> utterance is emitted.
    emitted.extend(processor.process_chunk("mic", make_silence_pcm16(300)))
    assert len(emitted) == 1
    utt = emitted[0]
    assert utt.channel == "mic"
    assert utt.speaker == "Вы"
    assert utt.start_ms == 0
    assert 480 <= utt.end_ms <= 520
    assert len(utt.pcm16) > 0
    assert processor.process_chunk("mic", make_silence_pcm16(300)) == []


def test_vad_splits_on_max_utterance_duration() -> None:
    processor = DualChannelAudioProcessor(
        VADConfig(
            frame_ms=20,
            energy_threshold=500,
            silence_ms=600,
            max_utterance_ms=1000,
        )
    )
    speech = make_tone_pcm16(2500, amplitude=9000)
    emitted = processor.process_chunk("mic", speech)
    assert len(emitted) == 2
    assert emitted[0].start_ms == 0
    assert emitted[0].end_ms == 1000
    assert emitted[1].start_ms == 1000
    assert emitted[1].end_ms == 2000

    tail = processor.flush()
    assert len(tail) == 1
    assert tail[0].start_ms == 2000
    assert tail[0].end_ms == 2500


def test_dual_channel_speakers_are_independent() -> None:
    processor = DualChannelAudioProcessor(silence_ms=400, frame_ms=20)
    assert processor.process_chunk("mic", make_tone_pcm16(300, amplitude=8000)) == []
    assert processor.process_chunk("system", make_tone_pcm16(400, amplitude=8000)) == []

    mic_out = processor.process_chunk("mic", make_silence_pcm16(500))
    assert [u.speaker for u in mic_out] == ["Вы"]
    assert all(u.channel == "mic" for u in mic_out)

    system_out = processor.process_chunk("system", make_silence_pcm16(500))
    assert [u.speaker for u in system_out] == ["Собеседник"]
    assert all(u.channel == "system" for u in system_out)


def test_flush_emits_partial_utterance() -> None:
    processor = DualChannelAudioProcessor(silence_ms=600, frame_ms=20)
    assert processor.process_chunk("system", make_tone_pcm16(300, amplitude=7000)) == []
    out = processor.flush()
    assert len(out) == 1
    assert out[0].channel == "system"
    assert out[0].speaker == "Собеседник"
    assert out[0].start_ms == 0
    assert out[0].end_ms == 300
    assert processor.flush() == []


def test_unknown_channel_raises() -> None:
    processor = DualChannelAudioProcessor()
    with pytest.raises(ValueError):
        processor.process_chunk("speaker", b"\x00\x00")
    with pytest.raises(ValueError):
        processor.flush_channel("speaker")


def test_odd_byte_chunk_is_tolerated() -> None:
    processor = DualChannelAudioProcessor(frame_ms=20, silence_ms=100)
    # Odd trailing byte is dropped, no crash.
    assert processor.process_chunk("mic", b"\x00\x00\x00") == []


# ---------------------------------------------------------------------------
# Transcriber wrapper
# ---------------------------------------------------------------------------


def test_transcriber_uses_injected_function_and_prompt() -> None:
    calls: list[dict] = []

    def fake_transcribe(audio, path_or_hf_repo=None, initial_prompt=None, language=None):
        calls.append(
            {
                "audio": audio,
                "model": path_or_hf_repo,
                "prompt": initial_prompt,
                "language": language,
            }
        )
        return {"text": " Привет, API! ", "language": "ru", "segments": [{"text": "x"}]}

    transcriber = Transcriber(
        model="test-whisper",
        initial_prompt="IT, API, релиз",
        transcribe_fn=fake_transcribe,
    )
    assert transcriber.is_available() is True
    assert transcriber.model_loaded is False

    pcm = make_tone_pcm16(200, amplitude=6000)
    result = transcriber.transcribe(pcm)
    assert result.text == "Привет, API!"
    assert result.language == "ru"
    assert result.segments == [{"text": "x"}]
    assert len(calls) == 1
    call = calls[0]
    assert call["model"] == "test-whisper"
    assert call["prompt"] == "IT, API, релиз"
    assert call["language"] is None
    audio = call["audio"]
    assert isinstance(audio, np.ndarray)
    assert audio.dtype == np.float32
    assert audio.shape == (3200,)
    assert float(np.max(np.abs(audio))) <= 1.0

    transcriber.transcribe(pcm, language="kk", initial_prompt="custom")
    assert calls[1]["language"] == "kk"
    assert calls[1]["prompt"] == "custom"


def test_transcriber_empty_audio_skips_backend() -> None:
    def fail_if_called(*args, **kwargs):  # pragma: no cover
        raise AssertionError("should not be called for empty audio")

    transcriber = Transcriber(transcribe_fn=fail_if_called)
    result = transcriber.transcribe(b"")
    assert result.text == ""
    result2 = transcriber.transcribe(b"")
    assert result2.text == ""
    # String result is tolerated as well.
    tr2 = Transcriber(transcribe_fn=lambda audio, **kwargs: "  Готово  ")
    assert tr2.transcribe(make_tone_pcm16(50)).text == "Готово"


def test_transcriber_missing_mlx_raises_clear_error(monkeypatch) -> None:
    import app.stt as stt_module

    def boom(name):
        raise ImportError("mlx_whisper not installed")

    monkeypatch.setattr(stt_module.importlib, "import_module", boom)
    monkeypatch.setattr(stt_module.importlib.util, "find_spec", lambda name: None)
    transcriber = Transcriber()
    assert transcriber.is_available() is False
    with pytest.raises(TranscriberUnavailableError):
        transcriber.transcribe(make_tone_pcm16(100))


def test_transcriber_rejects_wrong_sample_rate() -> None:
    transcriber = Transcriber(transcribe_fn=lambda audio, **kwargs: {"text": "x"})
    with pytest.raises(ValueError):
        transcriber.transcribe(make_tone_pcm16(100), sample_rate=8000)


# ---------------------------------------------------------------------------
# Audio storage and conversion
# ---------------------------------------------------------------------------


def test_build_session_wav_bytes_is_stereo() -> None:
    mic = make_tone_pcm16(100, amplitude=4000)
    system = make_tone_pcm16(200, amplitude=3000)
    wav_bytes = build_session_wav_bytes(mic, system)
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.getnframes() == 3200  # longest channel = 200 ms
        frames = wf.readframes(1600)
    samples = np.frombuffer(frames, dtype="<i2").reshape(-1, 2)
    assert int(np.max(np.abs(samples[:, 0]))) > 0
    assert int(np.max(np.abs(samples[:, 1]))) > 0
    # After the 100 ms mic ends, right channel still has system audio.
    tail = np.frombuffer(
        wave.open(io.BytesIO(wav_bytes), "rb").readframes(3200), dtype="<i2"
    ).reshape(-1, 2)[2000:]
    assert int(np.max(np.abs(tail[:, 1]))) > 0
    assert int(np.max(np.abs(tail[:, 0]))) == 0


def test_audio_session_storage_saves_raw_and_finalizes(tmp_path: Path) -> None:
    seen_wav: dict[str, object] = {}

    def fake_converter(wav_path: Path, m4a_path: Path) -> Path:
        with wave.open(str(wav_path), "rb") as wf:
            seen_wav["channels"] = wf.getnchannels()
            seen_wav["rate"] = wf.getframerate()
            seen_wav["frames"] = wf.getnframes()
        m4a_path.parent.mkdir(parents=True, exist_ok=True)
        m4a_path.write_bytes(b"fake-m4a-data")
        return m4a_path

    storage = AudioSessionStorage(tmp_path, "meeting-1", converter=fake_converter)
    storage.append_pcm("mic", make_tone_pcm16(120, amplitude=5000))
    storage.append_pcm("system", make_silence_pcm16(200))
    assert storage.raw_paths["mic"].exists()
    assert storage.raw_paths["system"].exists()
    assert storage.raw_paths["mic"].stat().st_size == 120 * 16 * 2

    out = storage.finalize()
    assert out is not None
    assert out == storage.default_output_path
    assert out.exists()
    assert out.read_bytes() == b"fake-m4a-data"
    assert seen_wav == {"channels": 2, "rate": 16000, "frames": 3200}
    # Raw files are cleaned up after successful conversion by default.
    assert not storage.raw_paths["mic"].exists()
    assert not storage.raw_dir.exists()


def test_audio_session_storage_without_audio_returns_none(tmp_path: Path) -> None:
    called = False

    def fake_converter(wav_path: Path, m4a_path: Path) -> Path:  # pragma: no cover
        nonlocal called
        called = True
        return m4a_path

    storage = AudioSessionStorage(tmp_path, "empty", converter=fake_converter)
    assert storage.finalize() is None
    assert called is False


def test_convert_wav_uses_afconvert_and_falls_back_to_ffmpeg(tmp_path: Path) -> None:
    wav = tmp_path / "in.wav"
    wav.write_bytes(b"RIFFfake")
    m4a = tmp_path / "out.m4a"
    commands: list[list[str]] = []

    def runner(cmd, check, capture_output):
        commands.append(cmd)
        Path(cmd[-1]).write_bytes(b"m4a")
        return None

    result = convert_wav_to_m4a(
        wav,
        m4a,
        runner=runner,
        which=lambda name: "/usr/bin/afconvert" if name == "afconvert" else None,
    )
    assert result == m4a
    assert commands[0][0] == "afconvert"
    assert "-f" in commands[0] and "m4af" in commands[0]

    m4a2 = tmp_path / "out2.m4a"
    commands.clear()

    def fallback_runner(cmd, check, capture_output):
        commands.append(cmd)
        if cmd[0] == "afconvert":
            raise RuntimeError("afconvert failed")
        Path(cmd[-1]).write_bytes(b"m4a-ffmpeg")

    result2 = convert_wav_to_m4a(
        wav,
        m4a2,
        runner=fallback_runner,
        which=lambda name: "/usr/bin/" + name if name in {"afconvert", "ffmpeg"} else None,
    )
    assert result2 == m4a2
    assert [cmd[0] for cmd in commands] == ["afconvert", "ffmpeg"]
    assert m4a2.read_bytes() == b"m4a-ffmpeg"

    with pytest.raises(AudioConversionError):
        convert_wav_to_m4a(wav, tmp_path / "none.m4a", which=lambda name: None)


def test_cleanup_expired_audio_respects_retention(tmp_path: Path) -> None:
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    old = audio_dir / "old.m4a"
    new = audio_dir / "new.m4a"
    old.write_bytes(b"old")
    new.write_bytes(b"new")
    now = datetime(2026, 12, 17, 12, 0, tzinfo=timezone.utc)
    old_ts = (now - timedelta(days=40)).timestamp()
    new_ts = (now - timedelta(days=1)).timestamp()
    os.utime(old, (old_ts, old_ts))
    os.utime(new, (new_ts, new_ts))

    assert cleanup_expired_audio(tmp_path, -1, now=now) == []
    assert old.exists() and new.exists()

    deleted = cleanup_expired_audio(tmp_path, 30, now=now)
    assert deleted == [old]
    assert not old.exists()
    assert new.exists()

    all_deleted = cleanup_expired_audio(tmp_path, 0, now=now)
    assert all_deleted == [new]
    assert not new.exists()
    assert cleanup_expired_audio(tmp_path, 30, now=now) == []


def test_cleanup_expired_audio_removes_old_orphaned_raw_dirs(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_audio"
    old_dir = raw_dir / "old-meeting"
    new_dir = raw_dir / "new-meeting"
    old_dir.mkdir(parents=True)
    new_dir.mkdir(parents=True)
    (old_dir / "mic.pcm").write_bytes(b"old")
    (new_dir / "mic.pcm").write_bytes(b"new")
    now = datetime(2026, 12, 17, 12, 0, tzinfo=timezone.utc)
    old_ts = (now - timedelta(days=40)).timestamp()
    new_ts = (now - timedelta(days=1)).timestamp()
    os.utime(old_dir, (old_ts, old_ts))
    os.utime(new_dir, (new_ts, new_ts))

    assert cleanup_expired_audio(tmp_path, -1, now=now) == []
    assert old_dir.exists() and new_dir.exists()

    deleted = cleanup_expired_audio(tmp_path, 30, now=now)
    assert deleted == [old_dir]
    assert not old_dir.exists()
    assert new_dir.exists()

    all_deleted = cleanup_expired_audio(tmp_path, 0, now=now)
    assert all_deleted == [new_dir]
    assert not new_dir.exists()


def test_audio_session_storage_finalize_retries_after_conversion_failure(
    tmp_path: Path,
) -> None:
    attempts = 0

    def flaky_converter(wav_path: Path, m4a_path: Path) -> Path:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise AudioConversionError("conversion failed")
        m4a_path.parent.mkdir(parents=True, exist_ok=True)
        m4a_path.write_bytes(b"retried-m4a")
        return m4a_path

    storage = AudioSessionStorage(tmp_path, "retry-meeting", converter=flaky_converter)
    storage.append_pcm("mic", make_tone_pcm16(120, amplitude=5000))

    with pytest.raises(AudioConversionError):
        storage.finalize()
    assert attempts == 1
    assert storage.raw_paths["mic"].exists()
    assert not storage.default_output_path.exists()

    out = storage.finalize()
    assert attempts == 2
    assert out == storage.default_output_path
    assert out.exists()
    assert out.read_bytes() == b"retried-m4a"
    assert not storage.raw_dir.exists()


def test_echo_suppressor_filters_system_leak_and_preserves_distinct_speech() -> None:
    suppressor = EchoSuppressor()
    suppressor.record_system("Привет, как дела с деплоем?", 1000, 3000)

    assert suppressor.is_echo("Привет как дела с деплоем", 1100, 3100) is True
    assert suppressor.is_echo("Всё отлично, уже выкатили на прод", 3200, 5000) is False
    assert suppressor.is_echo("Да", 1200, 1500) is False
    assert suppressor.is_echo("Привет как дела с деплоем", 10000, 12000) is False


def test_processor_pop_partial_and_custom_speech_detector() -> None:
    from app.stt import make_tone_pcm16

    # Custom speech detector simulating Silero VAD (treats any chunk as speech)
    proc = DualChannelAudioProcessor(
        silence_ms=600,
        speech_detector=lambda samples: float(np.max(np.abs(samples))) > 1000,
    )
    tone = make_tone_pcm16(1000, amplitude=5000)
    emitted = proc.process_chunk("mic", tone)
    assert emitted == []

    partial = proc.pop_partial("mic", min_duration_ms=900, step_ms=900)
    assert partial is not None
    assert partial.channel == "mic"
    assert partial.duration_ms >= 900

    # Immediate second call before another step_ms should return None
    assert proc.pop_partial("mic", min_duration_ms=900, step_ms=900) is None

    # Additional 1000ms speech triggers next partial
    proc.process_chunk("mic", tone)
    partial2 = proc.pop_partial("mic", min_duration_ms=900, step_ms=900)
    assert partial2 is not None
    assert partial2.duration_ms > partial.duration_ms


def test_denoise_pcm16_attenuates_low_frequency_hum() -> None:
    hum = make_tone_pcm16(200, frequency=40.0, amplitude=6000.0)
    cleaned = denoise_pcm16(hum)
    assert len(cleaned) == len(hum)
    hum_rms = float(np.sqrt(np.mean(np.frombuffer(hum, dtype="<i2").astype(np.float64) ** 2)))
    clean_rms = float(np.sqrt(np.mean(np.frombuffer(cleaned, dtype="<i2").astype(np.float64) ** 2)))
    assert clean_rms < hum_rms * 0.2


def test_speaker_diarizer_separates_distinct_acoustic_profiles() -> None:
    diarizer = SpeakerDiarizer(similarity_threshold=0.92)
    voice_a = make_tone_pcm16(700, frequency=220.0, amplitude=6000.0)
    voice_b = make_tone_pcm16(700, frequency=1800.0, amplitude=6000.0)

    label_a1 = diarizer.identify(voice_a)
    label_a2 = diarizer.identify(voice_a)
    label_b = diarizer.identify(voice_b)

    assert label_a1 == "Собеседник"
    assert label_a2 == "Собеседник"
    assert label_b == "Собеседник 2"


def test_is_whisper_hallucination_filters_artifacts_and_prompt_leaks() -> None:
    prompt = "IT, API, деплой, релиз, созвон, бэклог, спринт"
    assert is_whisper_hallucination("Субтитры создавал DimaTorzok", prompt) is True
    assert is_whisper_hallucination("lampaa 0500500500500500500500", prompt) is True
    assert is_whisper_hallucination("Деплой, релиз, созвон, бэклог, спринт", prompt) is True
    assert is_whisper_hallucination("Zocera, деплой, релиз, позвон, бэклог, спринт", prompt) is True
    assert is_whisper_hallucination("бэклог, спринт", prompt) is True
    # Real sentences containing prompt words should NOT be filtered
    assert is_whisper_hallucination("Давайте перенесём деплой и релиз на пятницу", prompt) is False


def test_normalize_pcm16_agc_boosts_quiet_speech_and_keeps_silence() -> None:
    from app.stt import make_silence_pcm16, make_tone_pcm16

    quiet = make_tone_pcm16(200, amplitude=400.0)
    boosted = normalize_pcm16_agc(quiet)
    quiet_rms = float(np.sqrt(np.mean(np.frombuffer(quiet, dtype="<i2").astype(np.float64) ** 2)))
    boosted_rms = float(np.sqrt(np.mean(np.frombuffer(boosted, dtype="<i2").astype(np.float64) ** 2)))
    assert boosted_rms > quiet_rms * 3.0

    silence = make_silence_pcm16(200)
    assert normalize_pcm16_agc(silence) == silence


def test_pre_speech_buffer_captures_frames_before_speech_onset() -> None:
    from app.stt import make_silence_pcm16, make_tone_pcm16

    proc = DualChannelAudioProcessor(pre_speech_ms=300, silence_ms=600)
    # 600ms of silence -> 300ms retained in pre-speech ring buffer
    proc.process_chunk("mic", make_silence_pcm16(600))
    proc.process_chunk("mic", make_tone_pcm16(500, amplitude=5000))
    utts = proc.process_chunk("mic", make_silence_pcm16(700))
    assert len(utts) == 1
    # Start timestamp should be pulled back by ~300ms
    assert utts[0].start_ms <= 330


def test_transcriber_retries_disallowed_auto_language_as_ru() -> None:
    calls: list[str | None] = []

    def multi_fn(audio, path_or_hf_repo=None, initial_prompt=None, language=None):
        calls.append(language)
        if language is None:
            return {"text": "こんにちは", "language": "ja"}
        return {"text": "Привет, проверяем", "language": "ru"}

    tr = Transcriber(transcribe_fn=multi_fn, restrict_languages=True)
    from app.stt import make_tone_pcm16

    res = tr.transcribe(make_tone_pcm16(500))
    assert calls == [None, "ru"]
    assert res.language == "ru"
    assert res.text == "Привет, проверяем"


def test_transcriber_groq_and_automatic_local_fallback() -> None:
    from app.stt import make_tone_pcm16

    pcm = make_tone_pcm16(400)
    tr_ok = Transcriber(
        stt_provider="groq",
        groq_api_key="gsk_fake",
        groq_transcribe_fn=lambda wav, **kw: {"text": "Распознано через Groq", "language": "ru"},
        transcribe_fn=lambda *a, **kw: {"text": "Локальный фолбэк", "language": "ru"},
    )
    res_ok = tr_ok.transcribe(pcm)
    assert res_ok.text == "Распознано через Groq"

    def broken_groq(*args, **kwargs):
        raise RuntimeError("Groq network timeout")

    tr_fb = Transcriber(
        stt_provider="groq",
        groq_api_key="gsk_fake",
        groq_transcribe_fn=broken_groq,
        transcribe_fn=lambda *a, **kw: {"text": "Локальный фолбэк", "language": "ru"},
    )
    res_fb = tr_fb.transcribe(pcm)
    assert res_fb.text == "Локальный фолбэк"

    # allow_cloud=False routes partials locally without calling Groq
    res_local_only = tr_ok.transcribe(pcm, allow_cloud=False)
    assert res_local_only.text == "Локальный фолбэк"

    # Low-confidence noise / sneeze segments are suppressed
    tr_noisy = Transcriber(
        transcribe_fn=lambda *a, **kw: {
            "text": "Okay",
            "language": "en",
            "segments": [{"text": "Okay", "no_speech_prob": 0.85, "avg_logprob": -1.5}],
        }
    )
    assert tr_noisy.transcribe(pcm).text == ""


def test_transcriber_parakeet_and_local_fallback():
    pcm = (np.ones(16000, dtype=np.float32) * 0.25).tobytes()
    local_calls: list[str] = []

    def fake_local(audio, **kwargs):
        local_calls.append(kwargs.get("path_or_hf_repo", ""))
        return {"text": "Локальный фолбэк", "language": "ru", "segments": []}

    parakeet_calls: list[tuple[str, int]] = []

    def fake_parakeet(wav_bytes: bytes, *, model: str):
        parakeet_calls.append((model, len(wav_bytes)))
        return {"text": "Привет, это тест Parakeet", "language": "ru"}

    tr = Transcriber(
        stt_provider="parakeet",
        parakeet_model="mlx-community/parakeet-tdt-0.6b-v3",
        transcribe_fn=fake_local,
        parakeet_transcribe_fn=fake_parakeet,
    )
    res = tr.transcribe(pcm)
    assert res.text == "Привет, это тест Parakeet"
    assert len(parakeet_calls) == 1
    assert parakeet_calls[0][0] == "mlx-community/parakeet-tdt-0.6b-v3"
    assert local_calls == []

    def failing_parakeet(wav_bytes: bytes, *, model: str):
        raise RuntimeError("parakeet model unavailable")

    tr_fb = Transcriber(
        stt_provider="parakeet",
        parakeet_model="mlx-community/parakeet-tdt-0.6b-v3",
        transcribe_fn=fake_local,
        parakeet_transcribe_fn=failing_parakeet,
    )
    res_fb = tr_fb.transcribe(pcm)
    assert res_fb.text == "Локальный фолбэк"
    assert len(local_calls) == 1

