"""Streaming speech-to-text pipeline for CallScribe.

Contains:
- Energy/RMS VAD with per-channel buffers for ``mic`` ("Вы") and
  ``system`` ("Собеседник") PCM16 16 kHz mono streams.
- Lazy :class:`Transcriber` wrapper around ``mlx_whisper.transcribe`` with
  dependency injection for tests (``transcribe_fn``).
- Raw PCM session storage and conversion to compressed ``.m4a`` via
  macOS ``afconvert`` or ``ffmpeg``.
- Audio retention cleanup helpers.

``mlx_whisper`` is intentionally imported lazily so the backend and the test
suite work on machines without the optional multi-gigabyte package/weights.
"""

from __future__ import annotations

import importlib
import importlib.util
import io
import logging
import math
import re
import shutil
import subprocess
import sys
import tempfile
import wave
from collections import deque
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
CHANNEL_SPEAKERS: dict[str, str] = {
    "mic": "Вы",
    "system": "Собеседник",
}
VALID_CHANNELS = frozenset(CHANNEL_SPEAKERS)
DEFAULT_INITIAL_PROMPT = ""
RAW_AUDIO_SUBDIR = "raw_audio"
AUDIO_SUBDIR = "audio"


class STTError(RuntimeError):
    """Base error for STT/audio processing failures."""


class TranscriberUnavailableError(STTError):
    """Raised when mlx-whisper is not installed and no mock was injected."""


class AudioConversionError(STTError):
    """Raised when raw PCM/WAV cannot be converted to .m4a."""


# ---------------------------------------------------------------------------
# PCM helpers
# ---------------------------------------------------------------------------


def _coerce_pcm16_bytes(data: bytes | bytearray | memoryview | np.ndarray) -> bytes:
    if isinstance(data, np.ndarray):
        if data.dtype != np.int16:
            data = data.astype(np.int16)
        return np.ascontiguousarray(data, dtype="<i2").tobytes()
    if isinstance(data, (bytes, bytearray, memoryview)):
        return bytes(data)
    raise TypeError(f"Unsupported PCM16 payload type: {type(data)!r}")


def pcm16_to_int16(data: bytes | bytearray | memoryview | np.ndarray) -> np.ndarray:
    """Convert little-endian PCM16 bytes (or an int16 array) to a numpy view."""
    raw = _coerce_pcm16_bytes(data)
    if len(raw) % 2:
        raw = raw[:-1]
    if not raw:
        return np.empty(0, dtype=np.int16)
    return np.frombuffer(raw, dtype="<i2").astype(np.int16, copy=False)


def rms_energy(samples: np.ndarray) -> float:
    """Root-mean-square amplitude of an int16/float PCM frame."""
    if samples.size == 0:
        return 0.0
    arr = samples.astype(np.float64, copy=False)
    return float(math.sqrt(float(np.mean(arr * arr))))


def denoise_pcm16(pcm16: bytes, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Apply lightweight high-pass (>80 Hz) and soft spectral gating to PCM16 audio."""
    samples = pcm16_to_int16(pcm16)
    if samples.size < 256:
        return bytes(pcm16)
    arr = samples.astype(np.float32) / 32768.0
    spectrum = np.fft.rfft(arr)
    freqs = np.fft.rfftfreq(arr.size, d=1.0 / sample_rate)
    spectrum[freqs < 80.0] = 0.0
    mag = np.abs(spectrum)
    noise_floor = float(np.percentile(mag, 20)) * 1.4
    if noise_floor > 0.0:
        gain = np.clip((mag - noise_floor) / (mag + 1e-8), 0.15, 1.0)
        spectrum = spectrum * gain
    cleaned = np.fft.irfft(spectrum, n=arr.size)
    clipped = np.clip(cleaned * 32768.0, -32768.0, 32767.0).astype("<i2")
    return clipped.tobytes()


def normalize_pcm16_agc(
    pcm16: bytes,
    *,
    target_dbfs: float = -20.0,
    max_gain_db: float = 24.0,
) -> bytes:
    """Automatic Gain Control (AGC) to boost quiet/far-field speech to target dBFS."""
    samples = pcm16_to_int16(pcm16)
    if samples.size == 0:
        return bytes(pcm16)
    arr = samples.astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(arr * arr)))
    # Do not amplify digital silence (< -65 dBFS)
    if rms < 5.6e-4:
        return bytes(pcm16)
    current_dbfs = 20.0 * math.log10(rms)
    gain_db = min(max(target_dbfs - current_dbfs, 0.0), max_gain_db)
    if gain_db <= 0.5:
        return bytes(pcm16)
    gain = 10.0 ** (gain_db / 20.0)
    boosted = np.tanh(arr * gain) if gain > 4.0 else np.clip(arr * gain, -1.0, 1.0)
    return np.clip(boosted * 32767.0, -32768.0, 32767.0).astype("<i2").tobytes()


class SpeakerDiarizer:
    """Lightweight online acoustic speaker clustering for multi-speaker calls."""

    def __init__(
        self,
        *,
        sample_rate: int = SAMPLE_RATE,
        similarity_threshold: float = 0.90,
        max_speakers: int = 6,
    ) -> None:
        self.sample_rate = sample_rate
        self.similarity_threshold = similarity_threshold
        self.max_speakers = max_speakers
        self._centroids: list[np.ndarray] = []
        self._counts: list[int] = []

    def _extract_features(self, pcm16: bytes) -> np.ndarray | None:
        samples = pcm16_to_int16(pcm16)
        if samples.size < int(self.sample_rate * 0.4):
            return None
        arr = samples.astype(np.float64) / 32768.0
        rms = float(np.sqrt(np.mean(arr * arr)))
        if rms < 0.005:
            return None
        mag = np.abs(np.fft.rfft(arr))
        freqs = np.fft.rfftfreq(arr.size, d=1.0 / self.sample_rate)
        edges = np.geomspace(80.0, min(7500.0, self.sample_rate / 2.0), num=9)
        bands = []
        for low, high in zip(edges[:-1], edges[1:]):
            mask = (freqs >= low) & (freqs < high)
            band_energy = float(np.mean(mag[mask])) if np.any(mask) else 0.0
            bands.append(math.log1p(band_energy))
        zcr = float(np.mean(np.abs(np.diff(np.signbit(arr)))))
        centroid = float(np.sum(freqs * mag) / (np.sum(mag) + 1e-8)) / 4000.0
        vec = np.array(bands + [zcr * 10.0, centroid], dtype=np.float64)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0.0 else None

    def identify(self, pcm16: bytes, default_label: str = "Собеседник") -> str:
        feat = self._extract_features(pcm16)
        if feat is None:
            return default_label
        if not self._centroids:
            self._centroids.append(feat)
            self._counts.append(1)
            return default_label

        sims = [float(np.dot(feat, c)) for c in self._centroids]
        best_idx = int(np.argmax(sims))
        if sims[best_idx] >= self.similarity_threshold or len(self._centroids) >= self.max_speakers:
            n = self._counts[best_idx]
            updated = (self._centroids[best_idx] * n + feat) / (n + 1)
            norm = float(np.linalg.norm(updated))
            self._centroids[best_idx] = updated / norm if norm > 0.0 else updated
            self._counts[best_idx] = n + 1
            return default_label if best_idx == 0 else f"{default_label} {best_idx + 1}"

        self._centroids.append(feat)
        self._counts.append(1)
        idx = len(self._centroids) - 1
        return f"{default_label} {idx + 1}"


def make_tone_pcm16(
    duration_ms: int,
    *,
    sample_rate: int = SAMPLE_RATE,
    frequency: float = 440.0,
    amplitude: float = 8000.0,
) -> bytes:
    """Generate a synthetic sine wave in PCM16 format (handy for tests)."""
    n = int(sample_rate * duration_ms / 1000)
    t = np.arange(n, dtype=np.float64) / sample_rate
    wave_data = amplitude * np.sin(2.0 * math.pi * frequency * t)
    return np.clip(np.round(wave_data), -32768, 32767).astype("<i2").tobytes()


def make_silence_pcm16(duration_ms: int, *, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Generate silence in PCM16 format."""
    return bytes(int(sample_rate * duration_ms / 1000) * 2)


# ---------------------------------------------------------------------------
# VAD and dual-channel streaming processor
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class VADConfig:
    """Configuration for the voice activity detector (Silero or energy-based)."""

    sample_rate: int = SAMPLE_RATE
    frame_ms: int = 30
    energy_threshold: float = 500.0
    silence_ms: int = 600
    max_utterance_ms: int = 15000
    min_utterance_ms: int = 0
    pre_speech_ms: int = 0
    use_silero: bool = False
    silero_threshold: float = 0.45


class SileroVADDetector:
    """Lazy wrapper around ``silero-vad`` for 16 kHz mono speech detection."""

    def __init__(self, threshold: float = 0.45, sample_rate: int = SAMPLE_RATE) -> None:
        self.threshold = threshold
        self.sample_rate = sample_rate
        self._model: Any = None
        self._torch: Any = None
        self._failed = False

    def _ensure_loaded(self) -> bool:
        if self._model is not None:
            return True
        if self._failed:
            return False
        try:
            import torch  # noqa: PLC0415
            from silero_vad import load_silero_vad  # noqa: PLC0415

            self._torch = torch
            self._model = load_silero_vad()
            return True
        except Exception as exc:  # pragma: no cover - optional runtime dependency
            logger.warning("Silero VAD unavailable, falling back to energy VAD: %s", exc)
            self._failed = True
            return False

    def is_speech(self, samples: np.ndarray) -> bool | None:
        """Return True/False if Silero is available, or None to trigger energy fallback."""
        if not self._ensure_loaded():
            return None
        if samples.size == 0:
            return False
        float_samples = samples.astype(np.float32) / 32768.0
        window = 512 if self.sample_rate == 16000 else 256
        if float_samples.size < window:
            padded = np.zeros(window, dtype=np.float32)
            padded[: float_samples.size] = float_samples
            float_samples = padded
        max_prob = 0.0
        with self._torch.no_grad():
            for offset in range(0, float_samples.size, window):
                chunk = float_samples[offset : offset + window]
                if chunk.size < window:
                    padded = np.zeros(window, dtype=np.float32)
                    padded[: chunk.size] = chunk
                    chunk = padded
                tensor = self._torch.from_numpy(chunk)
                prob = float(self._model(tensor, self.sample_rate).item())
                if prob > max_prob:
                    max_prob = prob
        return max_prob >= self.threshold


@dataclass(slots=True)
class Utterance:
    """A detected speech fragment on a single channel."""

    channel: str
    speaker: str
    pcm16: bytes
    start_ms: int
    end_ms: int
    sample_rate: int = SAMPLE_RATE

    @property
    def duration_ms(self) -> int:
        return max(self.end_ms - self.start_ms, 0)


def _normalize_echo_text(text: str) -> str:
    cleaned = re.sub(r"[^\w\s]", " ", text.lower(), flags=re.UNICODE)
    return re.sub(r"\s+", " ", cleaned).strip()


class EchoSuppressor:
    """Filters acoustic echo from the mic channel when system audio leaks via speakers."""

    def __init__(
        self,
        *,
        max_history: int = 24,
        lookback_ms: int = 1500,
        lookahead_ms: int = 500,
        similarity_threshold: float = 0.78,
    ) -> None:
        self._history: deque[tuple[int, int, str, set[str]]] = deque(maxlen=max_history)
        self.lookback_ms = lookback_ms
        self.lookahead_ms = lookahead_ms
        self.similarity_threshold = similarity_threshold

    def record_system(self, text: str, start_ms: int, end_ms: int) -> None:
        norm = _normalize_echo_text(text)
        if not norm:
            return
        self._history.append((start_ms, end_ms, norm, set(norm.split())))

    def is_echo(self, mic_text: str, mic_start_ms: int, mic_end_ms: int) -> bool:
        norm = _normalize_echo_text(mic_text)
        tokens = set(norm.split())
        # Never suppress very short acknowledgements ("да", "ок", "угу").
        if len(norm) < 6 or len(tokens) < 2:
            return False

        win_start = mic_start_ms - self.lookback_ms
        win_end = mic_end_ms + self.lookahead_ms
        for sys_start, sys_end, sys_norm, sys_tokens in self._history:
            if sys_end < win_start or sys_start > win_end:
                continue
            ratio = SequenceMatcher(None, norm, sys_norm).ratio()
            if ratio >= self.similarity_threshold:
                return True
            if sys_tokens:
                overlap = len(tokens & sys_tokens) / len(tokens)
                if overlap >= 0.80 and len(tokens & sys_tokens) >= 2:
                    return True
        return False


class _ChannelVAD:
    """Per-channel VAD state machine."""

    def __init__(
        self,
        channel: str,
        config: VADConfig,
        *,
        speech_detector: Callable[[np.ndarray], bool] | None = None,
    ) -> None:
        if channel not in CHANNEL_SPEAKERS:
            raise ValueError(f"Unknown audio channel: {channel!r}")
        self.channel = channel
        self.speaker = CHANNEL_SPEAKERS[channel]
        self.config = config
        self.frame_samples = max(
            int(config.sample_rate * config.frame_ms / 1000), 1
        )
        self._speech_detector = speech_detector
        self._silero = (
            SileroVADDetector(
                threshold=config.silero_threshold, sample_rate=config.sample_rate
            )
            if config.use_silero and speech_detector is None
            else None
        )
        self._pending = bytearray()
        self._next_sample = 0
        self._in_speech = False
        self._utt_audio = bytearray()
        self._utt_start_ms = 0
        self._utt_last_speech_end_ms = 0
        self._silence_ms = 0.0
        self._last_speech_ms = 0.0
        self._last_partial_duration_ms = 0.0
        max_pre_frames = max(int(config.pre_speech_ms / max(config.frame_ms, 1)), 0)
        self._pre_buffer: deque[tuple[bytes, int]] = deque(maxlen=max_pre_frames)

    def _make_utterance(self) -> Utterance | None:
        if not self._in_speech or not self._utt_audio:
            self._reset_utterance()
            return None
        duration = self._utt_last_speech_end_ms - self._utt_start_ms
        utterance = Utterance(
            channel=self.channel,
            speaker=self.speaker,
            pcm16=bytes(self._utt_audio),
            start_ms=max(self._utt_start_ms, 0),
            end_ms=max(self._utt_last_speech_end_ms, self._utt_start_ms),
            sample_rate=self.config.sample_rate,
        )
        self._reset_utterance()
        if duration < self.config.min_utterance_ms:
            return None
        return utterance

    def _reset_utterance(self) -> None:
        self._in_speech = False
        self._utt_audio = bytearray()
        self._silence_ms = 0.0
        self._last_speech_ms = 0.0
        self._utt_start_ms = 0
        self._utt_last_speech_end_ms = 0
        self._last_partial_duration_ms = 0.0

    def pop_partial(
        self, min_duration_ms: int = 900, step_ms: int = 900
    ) -> Utterance | None:
        if not self._in_speech or not self._utt_audio:
            return None
        duration = max(self._utt_last_speech_end_ms - self._utt_start_ms, 0)
        if duration < min_duration_ms:
            return None
        if duration - self._last_partial_duration_ms < step_ms:
            return None
        self._last_partial_duration_ms = float(duration)
        return Utterance(
            channel=self.channel,
            speaker=self.speaker,
            pcm16=bytes(self._utt_audio),
            start_ms=max(self._utt_start_ms, 0),
            end_ms=max(self._utt_last_speech_end_ms, self._utt_start_ms),
            sample_rate=self.config.sample_rate,
        )

    def _detect_speech(self, samples: np.ndarray) -> bool:
        if self._speech_detector is not None:
            return bool(self._speech_detector(samples))
        if self._silero is not None:
            silero_result = self._silero.is_speech(samples)
            if silero_result is not None:
                return silero_result
        return rms_energy(samples) >= self.config.energy_threshold

    def _process_frame(self, frame: bytes, n_samples: int) -> list[Utterance]:
        emitted: list[Utterance] = []
        samples = pcm16_to_int16(frame)
        is_speech = self._detect_speech(samples)

        frame_start_sample = self._next_sample
        frame_end_sample = frame_start_sample + n_samples
        self._next_sample = frame_end_sample

        start_ms = int(round(frame_start_sample * 1000 / self.config.sample_rate))
        end_ms = int(round(frame_end_sample * 1000 / self.config.sample_rate))
        frame_duration_ms = (frame_end_sample - frame_start_sample) * 1000.0 / self.config.sample_rate

        if is_speech:
            if not self._in_speech:
                self._in_speech = True
                self._utt_audio = bytearray()
                if self._pre_buffer:
                    self._utt_start_ms = self._pre_buffer[0][1]
                    for pre_frame, _ in self._pre_buffer:
                        self._utt_audio.extend(pre_frame)
                    self._pre_buffer.clear()
                else:
                    self._utt_start_ms = start_ms
                self._silence_ms = 0.0
            self._utt_audio.extend(frame)
            self._silence_ms = 0.0
            self._utt_last_speech_end_ms = end_ms
            self._last_speech_ms = frame_duration_ms
        elif self._in_speech:
            # Keep short internal pauses in the audio, but do not extend end_ms.
            self._utt_audio.extend(frame)
            self._silence_ms += frame_duration_ms
        elif self._pre_buffer.maxlen:
            self._pre_buffer.append((frame, start_ms))

        if self._in_speech:
            utterance_duration = self._utt_last_speech_end_ms - self._utt_start_ms
            if (
                self._silence_ms >= self.config.silence_ms
                or utterance_duration >= self.config.max_utterance_ms
            ):
                utt = self._make_utterance()
                if utt is not None:
                    emitted.append(utt)
        return emitted

    def feed(self, pcm16: bytes) -> list[Utterance]:
        if not pcm16:
            return []
        self._pending.extend(pcm16)
        frame_bytes = self.frame_samples * 2
        emitted: list[Utterance] = []
        while len(self._pending) >= frame_bytes:
            frame = bytes(self._pending[:frame_bytes])
            del self._pending[:frame_bytes]
            emitted.extend(self._process_frame(frame, self.frame_samples))
        return emitted

    def flush(self) -> list[Utterance]:
        emitted: list[Utterance] = []
        remaining = bytes(self._pending)
        self._pending.clear()
        if remaining:
            if len(remaining) % 2:
                remaining = remaining[:-1]
            if remaining:
                n_samples = len(remaining) // 2
                emitted.extend(self._process_frame(remaining, n_samples))
        utt = self._make_utterance()
        if utt is not None:
            emitted.append(utt)
        # Reset the sample clock's pending state but keep absolute clock intact.
        return emitted


class DualChannelAudioProcessor:
    """Split PCM16 16 kHz mono chunks by channel and segment speech with VAD."""

    def __init__(
        self,
        config: VADConfig | None = None,
        *,
        sample_rate: int | None = None,
        frame_ms: int | None = None,
        energy_threshold: float | None = None,
        silence_ms: int | None = None,
        max_utterance_ms: int | None = None,
        min_utterance_ms: int | None = None,
        pre_speech_ms: int | None = None,
        use_silero: bool | None = None,
        silero_threshold: float | None = None,
        speech_detector: Callable[[np.ndarray], bool] | None = None,
    ) -> None:
        base = config or VADConfig()
        overrides: dict[str, Any] = {}
        if sample_rate is not None:
            overrides["sample_rate"] = sample_rate
        if frame_ms is not None:
            overrides["frame_ms"] = frame_ms
        if energy_threshold is not None:
            overrides["energy_threshold"] = energy_threshold
        if silence_ms is not None:
            overrides["silence_ms"] = silence_ms
        if max_utterance_ms is not None:
            overrides["max_utterance_ms"] = max_utterance_ms
        if min_utterance_ms is not None:
            overrides["min_utterance_ms"] = min_utterance_ms
        if pre_speech_ms is not None:
            overrides["pre_speech_ms"] = pre_speech_ms
        if use_silero is not None:
            overrides["use_silero"] = use_silero
        if silero_threshold is not None:
            overrides["silero_threshold"] = silero_threshold
        if overrides:
            base = replace(base, **overrides)
        self.config = base
        self._channels: dict[str, _ChannelVAD] = {
            channel: _ChannelVAD(channel, base, speech_detector=speech_detector)
            for channel in CHANNEL_SPEAKERS
        }

    @property
    def speaker_for_channel(self) -> dict[str, str]:
        return dict(CHANNEL_SPEAKERS)

    def process_chunk(
        self, channel: str, pcm16: bytes | bytearray | memoryview | np.ndarray
    ) -> list[Utterance]:
        if channel not in self._channels:
            raise ValueError(
                f"Unknown audio channel: {channel!r}. Expected 'mic' or 'system'."
            )
        raw = _coerce_pcm16_bytes(pcm16)
        if len(raw) % 2:
            logger.warning(
                "Dropping odd trailing byte in %s PCM16 chunk (%d bytes)",
                channel,
                len(raw),
            )
            raw = raw[:-1]
        return self._channels[channel].feed(raw)

    def pop_partial(
        self,
        channel: str,
        min_duration_ms: int = 900,
        step_ms: int = 900,
    ) -> Utterance | None:
        if channel not in self._channels:
            raise ValueError(
                f"Unknown audio channel: {channel!r}. Expected 'mic' or 'system'."
            )
        return self._channels[channel].pop_partial(
            min_duration_ms=min_duration_ms, step_ms=step_ms
        )

    def flush_channel(self, channel: str) -> list[Utterance]:
        if channel not in self._channels:
            raise ValueError(
                f"Unknown audio channel: {channel!r}. Expected 'mic' or 'system'."
            )
        return self._channels[channel].flush()

    def flush(self) -> list[Utterance]:
        utterances: list[Utterance] = []
        for channel in ("mic", "system"):
            utterances.extend(self._channels[channel].flush())
        utterances.sort(key=lambda u: (u.start_ms, u.end_ms, u.channel))
        return utterances


# Friendly alias for imports/tests.
AudioProcessor = DualChannelAudioProcessor


# ---------------------------------------------------------------------------
# Whisper transcriber
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class TranscriptionResult:
    text: str
    language: str | None = None
    segments: list[dict[str, Any]] = field(default_factory=list)


_HALLUCINATION_PHRASES = (
    "субтитры создавал dimatorzok",
    "субтитры делал dimatorzok",
    "редактор субтитров",
    "подписывайтесь на канал",
    "продолжение следует...",
    "thank you for watching",
    "thanks for watching",
    "amara.org",
)
_LOOP_DIGITS_RE = re.compile(r"(\d{2,4})\1{5,}")
_LOOP_CHARS_RE = re.compile(r"(.)\1{12,}")


def is_whisper_hallucination(text: str, initial_prompt: str | None = None) -> bool:
    """Return True if Whisper output looks like a known silence/prompt hallucination."""
    cleaned = text.strip()
    if not cleaned:
        return True
    lowered = cleaned.lower()
    if any(phrase in lowered for phrase in _HALLUCINATION_PHRASES):
        return True
    if _LOOP_DIGITS_RE.search(cleaned) or _LOOP_CHARS_RE.search(cleaned):
        return True

    if initial_prompt:
        norm_text = _normalize_echo_text(cleaned)
        norm_prompt = _normalize_echo_text(initial_prompt)
        if norm_text and norm_prompt:
            text_tokens = norm_text.split()
            prompt_tokens = set(norm_prompt.split())
            # Prompt leakage: Whisper repeats the tail or distorted tokens of initial_prompt
            if len(text_tokens) >= 2 and norm_text in norm_prompt:
                return True
            matched = [tok for tok in text_tokens if tok in prompt_tokens]
            if len(matched) >= 2 and len(text_tokens) <= 8 and (len(matched) / len(text_tokens)) >= 0.55:
                return True
    return False


ALLOWED_AUTO_LANGUAGES = frozenset({"ru", "kk", "en", "russian", "kazakh", "english"})


class Transcriber:
    """Lazy wrapper around ``mlx_whisper.transcribe``.

    ``mlx_whisper`` is imported only on the first real transcription call.
    Pass ``transcribe_fn`` to inject a mock/custom function in tests.
    """

    def __init__(
        self,
        model: str = "mlx-community/whisper-large-v3-turbo",
        initial_prompt: str | None = None,
        language: str | None = None,
        *,
        transcribe_fn: Callable[..., Any] | None = None,
        groq_transcribe_fn: Callable[..., Any] | None = None,
        parakeet_transcribe_fn: Callable[..., Any] | None = None,
        sample_rate: int = SAMPLE_RATE,
        restrict_languages: bool | None = None,
        stt_provider: str = "local",
        parakeet_model: str = "mlx-community/parakeet-tdt-0.6b-v3",
        groq_api_key: str = "",
        groq_model: str = "whisper-large-v3",
    ) -> None:
        self.model = model
        self.model_name = model
        self.initial_prompt = (
            DEFAULT_INITIAL_PROMPT if initial_prompt is None else initial_prompt
        )
        self.language = language
        self.transcribe_fn = transcribe_fn
        self.groq_transcribe_fn = groq_transcribe_fn
        self.parakeet_transcribe_fn = parakeet_transcribe_fn
        self.sample_rate = sample_rate
        self.restrict_languages = (
            (transcribe_fn is None) if restrict_languages is None else restrict_languages
        )
        self.stt_provider = (stt_provider or "local").strip().lower()
        self.parakeet_model = (parakeet_model or "mlx-community/parakeet-tdt-0.6b-v3").strip()
        self.groq_api_key = (groq_api_key or "").strip()
        self.groq_model = (groq_model or "whisper-large-v3").strip()
        self.model_loaded = False
        self._mlx: Any = None
        self._parakeet: Any = None

    @staticmethod
    def _encode_wav_bytes(pcm16_bytes: bytes, sample_rate: int = SAMPLE_RATE) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm16_bytes)
        return buf.getvalue()

    def _transcribe_via_groq(
        self,
        pcm16_or_float: bytes | bytearray | memoryview | np.ndarray | Sequence[float],
        prompt: str,
        lang: str | None,
    ) -> Any:
        if isinstance(pcm16_or_float, (bytes, bytearray, memoryview)):
            pcm_bytes = _coerce_pcm16_bytes(pcm16_or_float)
        else:
            arr = self._to_float_audio(pcm16_or_float)
            pcm_bytes = np.clip(arr * 32767.0, -32768.0, 32767.0).astype("<i2").tobytes()
        wav_bytes = self._encode_wav_bytes(pcm_bytes, self.sample_rate)

        if self.groq_transcribe_fn is not None:
            return self.groq_transcribe_fn(
                wav_bytes, model=self.groq_model, prompt=prompt, language=lang
            )

        import httpx  # noqa: PLC0415

        data: dict[str, str] = {
            "model": self.groq_model,
            "response_format": "verbose_json",
            "temperature": "0",
        }
        if lang:
            data["language"] = lang
        if prompt.strip():
            data["prompt"] = prompt.strip()

        response = httpx.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {self.groq_api_key}"},
            data=data,
            files={"file": ("audio.wav", wav_bytes, "audio/wav")},
            timeout=30.0,
        )
        response.raise_for_status()
        return response.json()

    def _import_mlx(self) -> Any:
        if self._mlx is not None:
            return self._mlx
        try:
            module = importlib.import_module("mlx_whisper")
        except Exception as exc:  # pragma: no cover - depends on environment
            raise TranscriberUnavailableError(
                "mlx-whisper is not installed. Install it with "
                "`uv sync --extra mlx` on Apple Silicon, or inject a mock "
                "transcribe_fn for tests."
            ) from exc
        self._mlx = module
        return module

    def _import_parakeet(self) -> Any:
        if self._parakeet is not None:
            return self._parakeet
        try:
            import parakeet_mlx  # noqa: PLC0415

            self._parakeet = parakeet_mlx.from_pretrained(self.parakeet_model)
            return self._parakeet
        except Exception as exc:  # pragma: no cover - depends on environment
            raise TranscriberUnavailableError(
                "parakeet-mlx unavailable. Install with `uv add --optional mlx parakeet-mlx`."
            ) from exc

    def _transcribe_via_parakeet(
        self,
        pcm16_or_float: bytes | bytearray | memoryview | np.ndarray | Sequence[float],
    ) -> Any:
        if isinstance(pcm16_or_float, (bytes, bytearray, memoryview)):
            pcm_bytes = _coerce_pcm16_bytes(pcm16_or_float)
        else:
            arr = self._to_float_audio(pcm16_or_float)
            pcm_bytes = np.clip(arr * 32767.0, -32768.0, 32767.0).astype("<i2").tobytes()
        wav_bytes = self._encode_wav_bytes(pcm_bytes, self.sample_rate)
        if self.parakeet_transcribe_fn is not None:
            return self.parakeet_transcribe_fn(wav_bytes, model=self.parakeet_model)

        model = self._import_parakeet()
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            tmp.write(wav_bytes)
            tmp.flush()
            res = model.transcribe(tmp.name)
        self.model_loaded = True
        return {"text": getattr(res, "text", "") or "", "language": self.language or "ru"}

    def is_available(self) -> bool:
        if self.transcribe_fn is not None:
            return True
        if "mlx_whisper" in sys.modules:
            return sys.modules["mlx_whisper"] is not None
        try:
            return importlib.util.find_spec("mlx_whisper") is not None
        except (ImportError, ValueError):
            return False

    def _to_float_audio(
        self, pcm16: bytes | bytearray | memoryview | np.ndarray | Sequence[float]
    ) -> np.ndarray:
        if isinstance(pcm16, (bytes, bytearray, memoryview)):
            data = pcm16_to_int16(pcm16)
            return data.astype(np.float32) / 32768.0
        if isinstance(pcm16, np.ndarray):
            if pcm16.dtype == np.int16:
                return pcm16.astype(np.float32) / 32768.0
            arr = pcm16.astype(np.float32, copy=False)
            if arr.size and float(np.max(np.abs(arr))) > 1.5:
                arr = arr / 32768.0
            return np.ascontiguousarray(arr, dtype=np.float32)
        arr = np.asarray(pcm16, dtype=np.float32)
        if arr.size and float(np.max(np.abs(arr))) > 1.5:
            arr = arr / 32768.0
        return arr

    def transcribe(
        self,
        pcm16: bytes | bytearray | memoryview | np.ndarray | Sequence[float],
        sample_rate: int = SAMPLE_RATE,
        *,
        initial_prompt: str | None = None,
        language: str | None = None,
        allow_cloud: bool = True,
    ) -> TranscriptionResult:
        """Transcribe PCM16 16 kHz mono audio (or a normalized float array)."""
        if sample_rate != SAMPLE_RATE:
            raise ValueError(
                f"Transcriber expects {SAMPLE_RATE} Hz mono audio, got {sample_rate} Hz"
            )
        audio = self._to_float_audio(pcm16)
        prompt = self.initial_prompt if initial_prompt is None else initial_prompt
        lang = self.language if language is None else language
        if audio.size == 0:
            return TranscriptionResult(text="", language=lang)

        if self.stt_provider == "parakeet":
            try:
                raw_pk = self._transcribe_via_parakeet(pcm16)
                parsed_pk = self._parse_result(raw_pk, lang)
                if is_whisper_hallucination(parsed_pk.text, prompt):
                    return TranscriptionResult(text="", language=parsed_pk.language)
                return parsed_pk
            except Exception as exc:  # noqa: BLE001 - fallback to local mlx-whisper
                logger.warning(
                    "Parakeet STT failed (%s), falling back to local mlx-whisper",
                    type(exc).__name__,
                )

        use_groq = (
            allow_cloud
            and self.stt_provider == "groq"
            and (bool(self.groq_api_key) or self.groq_transcribe_fn is not None)
        )
        if use_groq:
            try:
                raw_groq = self._transcribe_via_groq(pcm16, prompt, lang)
                parsed_groq = self._parse_result(raw_groq, lang)
                if (
                    lang is None
                    and self.restrict_languages
                    and parsed_groq.language
                    and parsed_groq.language.lower() not in ALLOWED_AUTO_LANGUAGES
                ):
                    raw_groq_retry = self._transcribe_via_groq(pcm16, prompt, "ru")
                    parsed_groq = self._parse_result(raw_groq_retry, "ru")
                if (
                    parsed_groq.segments
                    and self._is_low_confidence_noise(parsed_groq.segments)
                ):
                    return TranscriptionResult(text="", language=parsed_groq.language)
                if is_whisper_hallucination(parsed_groq.text, prompt):
                    return TranscriptionResult(text="", language=parsed_groq.language)
                return parsed_groq
            except Exception as exc:  # noqa: BLE001 - fallback to local mlx-whisper
                logger.warning(
                    "Groq STT failed (%s), falling back to local mlx-whisper",
                    type(exc).__name__,
                )

        fn: Callable[..., Any]
        using_real_backend = False
        if self.transcribe_fn is not None:
            fn = self.transcribe_fn
            raw = fn(
                audio,
                path_or_hf_repo=self.model,
                initial_prompt=prompt,
                language=lang,
            )
        else:
            module = self._import_mlx()
            fn = module.transcribe
            using_real_backend = True
            raw = fn(
                audio,
                path_or_hf_repo=self.model,
                initial_prompt=prompt,
                language=lang,
                condition_on_previous_text=False,
                no_speech_threshold=0.6,
                compression_ratio_threshold=2.4,
                logprob_threshold=-1.0,
            )
        if using_real_backend:
            self.model_loaded = True

        parsed = self._parse_result(raw, lang)
        # If auto language detection picked an unexpected language (e.g. ja/tr/es),
        # retry once pinned to Russian so mixed ru/kk/en speech stays accurate.
        if (
            lang is None
            and self.restrict_languages
            and parsed.language
            and parsed.language.lower() not in ALLOWED_AUTO_LANGUAGES
        ):
            if using_real_backend:
                raw_retry = fn(
                    audio,
                    path_or_hf_repo=self.model,
                    initial_prompt=prompt,
                    language="ru",
                    condition_on_previous_text=False,
                    no_speech_threshold=0.6,
                    compression_ratio_threshold=2.4,
                    logprob_threshold=-1.0,
                )
            else:
                raw_retry = fn(
                    audio,
                    path_or_hf_repo=self.model,
                    initial_prompt=prompt,
                    language="ru",
                )
            parsed = self._parse_result(raw_retry, "ru")

        raw_segments = parsed.segments
        if raw_segments and self._is_low_confidence_noise(raw_segments):
            return TranscriptionResult(text="", language=parsed.language)
        if is_whisper_hallucination(parsed.text, prompt):
            return TranscriptionResult(text="", language=parsed.language)
        return parsed

    @staticmethod
    def _is_low_confidence_noise(segments: list[dict[str, Any]]) -> bool:
        """Return True when all Whisper segments indicate non-speech/noise (e.g. sneeze)."""
        checked = 0
        noisy = 0
        for seg in segments:
            no_speech = seg.get("no_speech_prob")
            avg_logprob = seg.get("avg_logprob")
            if no_speech is None and avg_logprob is None:
                continue
            checked += 1
            if (no_speech is not None and float(no_speech) >= 0.6) or (
                avg_logprob is not None and float(avg_logprob) < -1.1
            ):
                noisy += 1
        return checked > 0 and noisy == checked

    def transcribe_pcm(
        self,
        pcm16: bytes | bytearray | memoryview | np.ndarray,
        sample_rate: int = SAMPLE_RATE,
        *,
        initial_prompt: str | None = None,
        language: str | None = None,
    ) -> TranscriptionResult:
        """Alias for :meth:`transcribe`."""
        return self.transcribe(
            pcm16,
            sample_rate,
            initial_prompt=initial_prompt,
            language=language,
        )

    @staticmethod
    def _parse_result(raw: Any, requested_language: str | None) -> TranscriptionResult:
        text = ""
        detected_language: str | None = requested_language
        segments: list[dict[str, Any]] = []
        if isinstance(raw, Mapping):
            value = raw.get("text")
            text = value if isinstance(value, str) else str(value or "")
            lang_value = raw.get("language")
            if isinstance(lang_value, str) and lang_value.strip():
                detected_language = lang_value.strip()
            raw_segments = raw.get("segments")
            if isinstance(raw_segments, list):
                segments = [
                    dict(seg) for seg in raw_segments if isinstance(seg, Mapping)
                ]
        elif isinstance(raw, str):
            text = raw
        else:
            value = getattr(raw, "text", None)
            if value is not None:
                text = str(value)
                lang_value = getattr(raw, "language", None)
                if isinstance(lang_value, str) and lang_value.strip():
                    detected_language = lang_value.strip()
                raw_segments = getattr(raw, "segments", None)
                if isinstance(raw_segments, list):
                    segments = [
                        dict(seg) for seg in raw_segments if isinstance(seg, Mapping)
                    ]
            else:
                text = str(raw or "")
        return TranscriptionResult(
            text=text.strip(),
            language=detected_language,
            segments=segments,
        )


# ---------------------------------------------------------------------------
# Audio WAV/M4A storage and retention
# ---------------------------------------------------------------------------


def build_session_wav_bytes(
    mic_pcm: bytes, system_pcm: bytes, sample_rate: int = SAMPLE_RATE
) -> bytes:
    """Combine mic (left) and system (right) PCM16 into a stereo WAV file."""
    mic = pcm16_to_int16(mic_pcm)
    system = pcm16_to_int16(system_pcm)
    n = max(len(mic), len(system))
    interleaved = np.zeros((n, 2), dtype=np.int16)
    if len(mic):
        interleaved[: len(mic), 0] = mic
    if len(system):
        interleaved[: len(system), 1] = system
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(interleaved.astype("<i2").tobytes())
    return buf.getvalue()


def write_session_wav(
    path: Path,
    mic_pcm: bytes,
    system_pcm: bytes,
    sample_rate: int = SAMPLE_RATE,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(build_session_wav_bytes(mic_pcm, system_pcm, sample_rate))
    return path


def convert_wav_to_m4a(
    wav_path: Path | str,
    m4a_path: Path | str,
    *,
    runner: Callable[..., Any] = subprocess.run,
    which: Callable[[str], str | None] = shutil.which,
    bitrate: str = "96k",
) -> Path:
    """Convert a WAV file to compressed AAC ``.m4a``.

    Tries macOS ``afconvert`` first, then ``ffmpeg``. Raises
    :class:`AudioConversionError` if neither tool is available or both fail.
    ``runner``/``which`` are injectable for tests.
    """
    wav_path = Path(wav_path)
    m4a_path = Path(m4a_path)
    m4a_path.parent.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []

    if which("afconvert"):
        af_cmd = [
            "afconvert",
            "-f",
            "m4af",
            "-d",
            "aac",
            "-b",
            "96000",
            str(wav_path),
            str(m4a_path),
        ]
        try:
            runner(af_cmd, check=True, capture_output=True)
            if m4a_path.exists() and m4a_path.stat().st_size > 0:
                return m4a_path
            errors.append("afconvert produced no output")
        except Exception as exc:  # noqa: BLE001 - try next backend
            errors.append(f"afconvert: {type(exc).__name__}: {exc}")
            logger.warning("afconvert failed, trying ffmpeg: %s", type(exc).__name__)

    if which("ffmpeg"):
        ff_cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(wav_path),
            "-c:a",
            "aac",
            "-b:a",
            bitrate,
            "-movflags",
            "+faststart",
            str(m4a_path),
        ]
        try:
            runner(ff_cmd, check=True, capture_output=True)
            if m4a_path.exists() and m4a_path.stat().st_size > 0:
                return m4a_path
            errors.append("ffmpeg produced no output")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"ffmpeg: {type(exc).__name__}: {exc}")
            logger.warning("ffmpeg conversion failed: %s", type(exc).__name__)

    if not errors:
        errors.append("neither afconvert nor ffmpeg was found in PATH")
    raise AudioConversionError("; ".join(errors))


def _safe_meeting_component(meeting_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]", "_", str(meeting_id)).strip("._")
    return cleaned or "meeting"


class AudioSessionStorage:
    """Persist raw per-channel PCM for a session and finalize into .m4a."""

    def __init__(
        self,
        data_dir: Path | str,
        meeting_id: str,
        sample_rate: int = SAMPLE_RATE,
        *,
        save_raw: bool = True,
        keep_raw: bool = False,
        converter: Callable[[Path, Path], Any] | None = None,
    ) -> None:
        self.data_dir = Path(data_dir).expanduser()
        self.meeting_id = str(meeting_id)
        self.sample_rate = sample_rate
        self.save_raw = save_raw
        self.keep_raw = keep_raw
        self.converter = converter or convert_wav_to_m4a
        safe_id = _safe_meeting_component(self.meeting_id)
        self.raw_dir = self.data_dir / RAW_AUDIO_SUBDIR / safe_id
        self.audio_dir = self.data_dir / AUDIO_SUBDIR
        self.raw_paths: dict[str, Path] = {
            channel: self.raw_dir / f"{channel}.pcm" for channel in CHANNEL_SPEAKERS
        }
        self.default_output_path = self.audio_dir / f"{safe_id}.m4a"
        self._handles: dict[str, Any] = {}
        self._finalized = False

    def append_pcm(self, channel: str, pcm16: bytes) -> None:
        if channel not in VALID_CHANNELS:
            raise ValueError(f"Unknown audio channel: {channel!r}")
        if not self.save_raw:
            return
        raw = _coerce_pcm16_bytes(pcm16)
        if len(raw) % 2:
            raw = raw[:-1]
        if not raw:
            return
        handle = self._handles.get(channel)
        if handle is None:
            self.raw_dir.mkdir(parents=True, exist_ok=True)
            handle = open(self.raw_paths[channel], "wb")
            self._handles[channel] = handle
        handle.write(raw)
        handle.flush()

    def close(self) -> None:
        for handle in self._handles.values():
            try:
                handle.close()
            except Exception:  # pragma: no cover - defensive
                pass
        self._handles.clear()

    def read_raw_pcm(self, channel: str) -> bytes:
        if channel not in self.raw_paths:
            raise ValueError(f"Unknown audio channel: {channel!r}")
        self.close()
        path = self.raw_paths[channel]
        if not path.exists():
            return b""
        return path.read_bytes()

    def finalize(self, output_path: Path | str | None = None) -> Path | None:
        """Close raw files, convert combined audio to .m4a, return its path."""
        if self._finalized:
            out = Path(output_path) if output_path is not None else self.default_output_path
            return out if out.exists() else None
        self.close()
        mic_pcm = self.read_raw_pcm("mic")
        system_pcm = self.read_raw_pcm("system")
        if not mic_pcm and not system_pcm:
            self._finalized = True
            return None

        m4a_path = (
            Path(output_path).expanduser()
            if output_path is not None
            else self.default_output_path
        )
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        wav_path = self.raw_dir / f"{_safe_meeting_component(self.meeting_id)}.wav"
        write_session_wav(wav_path, mic_pcm, system_pcm, self.sample_rate)
        try:
            result = self.converter(wav_path, m4a_path)
            final_path = Path(result) if result is not None else m4a_path
            if not final_path.exists() and m4a_path.exists():
                final_path = m4a_path
            self._remove_file(wav_path)
            if final_path.exists():
                self._finalized = True
                if not self.keep_raw:
                    self._remove_raw_dir()
                return final_path
            return None
        except Exception:
            # Keep raw PCM for recovery/debugging if conversion failed.
            raise

    def cleanup(self) -> None:
        """Close handles and remove all raw files for this session."""
        self.close()
        self._remove_raw_dir()

    def _remove_file(self, path: Path) -> None:
        try:
            if path.exists():
                path.unlink()
        except OSError:  # pragma: no cover - defensive
            logger.warning("Failed to remove temporary file %s", path)

    def _remove_raw_dir(self) -> None:
        try:
            if self.raw_dir.exists():
                shutil.rmtree(self.raw_dir, ignore_errors=True)
        except OSError:  # pragma: no cover - defensive
            pass


def cleanup_expired_audio(
    data_dir: Path | str,
    retention_days: int,
    *,
    now: datetime | None = None,
) -> list[Path]:
    """Delete ``.m4a`` files and orphaned ``raw_audio`` dirs older than retention.

    ``-1`` keeps audio forever, ``0`` deletes all audio immediately.
    Returns the list of deleted paths.
    """
    if retention_days < 0:
        return []
    root = Path(data_dir).expanduser()
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    cutoff_ts = current.timestamp() - max(retention_days, 0) * 86400
    deleted: list[Path] = []

    audio_dir = root / AUDIO_SUBDIR
    if audio_dir.exists():
        for path in sorted(audio_dir.glob("*.m4a")):
            try:
                if retention_days == 0 or path.stat().st_mtime <= cutoff_ts:
                    path.unlink()
                    deleted.append(path)
            except OSError:
                logger.warning("Failed to remove expired audio file %s", path)

    raw_audio_dir = root / RAW_AUDIO_SUBDIR
    if raw_audio_dir.exists():
        for path in sorted(raw_audio_dir.iterdir()):
            if not path.is_dir():
                continue
            try:
                if retention_days == 0 or path.stat().st_mtime <= cutoff_ts:
                    shutil.rmtree(path)
                    deleted.append(path)
            except OSError:
                logger.warning("Failed to remove expired raw audio dir %s", path)
    return deleted


def apply_audio_retention(
    data_dir: Path | str,
    retention_days: int,
    *,
    now: datetime | None = None,
) -> list[Path]:
    """Alias for :func:`cleanup_expired_audio`."""
    return cleanup_expired_audio(data_dir, retention_days, now=now)


# Backwards-friendly alias for tests/tools.
cleanup_old_audio = cleanup_expired_audio
