"""Client for the Small AI SDK gateway (OpenAI-compatible).

Primary model with automatic fallback to a second model on 429 / 5xx /
timeout / connection errors, and on unparseable structured output.

SECURITY: the API key is never logged and never appears in exception
messages or in ``repr``.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

import openai
from openai import AsyncOpenAI, OpenAI
from pydantic import BaseModel, Field, ValidationError

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://ai.skiftrade.kz/v1"
DEFAULT_PRIMARY_MODEL = "vllm/deepseek-latest"
DEFAULT_FALLBACK_MODEL = "vllm/glm-latest"

# HTTP statuses always worth a retry on the next model:
# 408 (request timeout) and 429 (rate limit). Every 5xx is retryable too
# (covers 501/505/507 and CDN/proxy codes like 520-530).
_ALWAYS_RETRYABLE_STATUS_CODES = frozenset({408, 429})


def _is_retryable_status(status_code: int) -> bool:
    """408/429 and every 5xx are retryable on the fallback model."""
    return status_code in _ALWAYS_RETRYABLE_STATUS_CODES or 500 <= status_code < 600

_T = TypeVar("_T")
_ModelT = TypeVar("_ModelT", bound=BaseModel)


class LLMError(RuntimeError):
    """LLM call failed on all models (or returned unusable output)."""


class LLMConfigError(LLMError):
    """Client is misconfigured (e.g. SMALL_API_KEY is missing)."""


class UnusableResponseError(LLMError):
    """Model/gateway returned an empty or otherwise unusable response.

    Always triggers a fallback attempt with the next model.
    """


# ---------------------------------------------------------------------------
# Result models
# ---------------------------------------------------------------------------


class ActionItem(BaseModel):
    owner: str
    task: str
    deadline: str | None = None


class MeetingEntities(BaseModel):
    deadlines: list[str] = Field(default_factory=list)
    budgets: list[str] = Field(default_factory=list)
    people: list[str] = Field(default_factory=list)
    links_services: list[str] = Field(default_factory=list)


class MeetingSummaryResult(BaseModel):
    title: str
    summary: str
    decisions: list[str]
    action_items: list[ActionItem]


class CleanedSegment(BaseModel):
    id: int
    clean_text: str


class TranscriptCleanupResult(BaseModel):
    segments: list[CleanedSegment]


# ---------------------------------------------------------------------------
# JSON schemas (strict structured outputs: every property required,
# additionalProperties disabled everywhere, nullable fields typed).
# ---------------------------------------------------------------------------

_ACTION_ITEM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "owner": {"type": "string"},
        "task": {"type": "string"},
        "deadline": {"type": ["string", "null"]},
    },
    "required": ["owner", "task", "deadline"],
    "additionalProperties": False,
}

MEETING_SUMMARY_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "summary": {"type": "string"},
        "decisions": {"type": "array", "items": {"type": "string"}},
        "action_items": {"type": "array", "items": _ACTION_ITEM_SCHEMA},
    },
    "required": ["title", "summary", "decisions", "action_items"],
    "additionalProperties": False,
}

_CLEANED_SEGMENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "id": {"type": "integer"},
        "clean_text": {"type": "string"},
    },
    "required": ["id", "clean_text"],
    "additionalProperties": False,
}

TRANSCRIPT_CLEANUP_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "segments": {"type": "array", "items": _CLEANED_SEGMENT_SCHEMA},
    },
    "required": ["segments"],
    "additionalProperties": False,
}

_NOTHING_FOUND_MESSAGE = "В прошлых встречах по этому вопросу ничего не найдено."


def _is_fallback_trigger(exc: BaseException, *, structured: bool) -> bool:
    """True when the failure should move us to the next model."""
    if isinstance(exc, UnusableResponseError):
        return True
    if isinstance(exc, openai.APIStatusError):
        return _is_retryable_status(exc.status_code)
    if isinstance(exc, openai.APIConnectionError):  # includes APITimeoutError
        return True
    if structured and isinstance(exc, (json.JSONDecodeError, ValidationError)):
        return True
    return False


def _pick_text(item: dict, keys: tuple[str, ...]) -> str:
    """Return the first non-empty string among ``keys`` (tolerant input)."""
    for key in keys:
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _validate_cleanup_coverage(
    result: TranscriptCleanupResult, input_ids: list[int]
) -> None:
    """Ensure the model returned every input id exactly once.

    Raises UnusableResponseError (a fallback trigger) on missing ids,
    duplicated ids, or ids that were never in the input.
    """
    expected = set(input_ids)
    returned_ids = [segment.id for segment in result.segments]
    if len(set(returned_ids)) != len(returned_ids) or set(returned_ids) != expected:
        missing = sorted(expected - set(returned_ids))
        if missing:
            message = f"cleanup result misses input segment ids: {missing}"
        else:
            message = "cleanup result contains unknown or duplicate segment ids"
        raise UnusableResponseError(message)


class SmallAIClient:
    """Sync/async client for the Small AI gateway with model fallback."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        primary_model: str | None = None,
        fallback_model: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        raw_key = api_key if api_key is not None else os.environ.get("SMALL_API_KEY")
        self._api_key = (raw_key or "").strip()
        if not self._api_key:
            raise LLMConfigError(
                "SMALL_API_KEY is not configured: pass api_key to SmallAIClient "
                "or set the SMALL_API_KEY environment variable."
            )
        self.base_url = base_url or os.environ.get("SMALL_BASE_URL") or DEFAULT_BASE_URL
        self.primary_model = (
            primary_model
            or os.environ.get("SMALL_PRIMARY_MODEL")
            or DEFAULT_PRIMARY_MODEL
        )
        self.fallback_model = (
            fallback_model
            or os.environ.get("SMALL_FALLBACK_MODEL")
            or DEFAULT_FALLBACK_MODEL
        )
        self.timeout = timeout
        self._client_lock = threading.Lock()
        self._sync_client: OpenAI | None = None
        self._async_client: AsyncOpenAI | None = None

    def __repr__(self) -> str:  # never include the api key
        return (
            f"{type(self).__name__}(base_url={self.base_url!r}, "
            f"primary_model={self.primary_model!r}, "
            f"fallback_model={self.fallback_model!r}, timeout={self.timeout!r})"
        )

    # ------------------------------------------------------------------
    # SDK clients (lazy, so sync-only usage never builds an async client)
    # ------------------------------------------------------------------

    @property
    def _client(self) -> OpenAI:
        # Read the attribute once: a concurrent close() setting it to None
        # must not make us return None here.
        client = self._sync_client
        if client is None:
            with self._client_lock:
                client = self._sync_client
                if client is None:
                    client = self._sync_client = OpenAI(
                        base_url=self.base_url,
                        api_key=self._api_key,
                        timeout=self.timeout,
                        max_retries=0,
                    )
        return client

    @property
    def _aclient(self) -> AsyncOpenAI:
        client = self._async_client
        if client is None:
            with self._client_lock:
                client = self._async_client
                if client is None:
                    client = self._async_client = AsyncOpenAI(
                        base_url=self.base_url,
                        api_key=self._api_key,
                        timeout=self.timeout,
                        max_retries=0,
                    )
        return client

    def close(self) -> None:
        """Close the underlying sync SDK client (if it was created)."""
        with self._client_lock:
            client, self._sync_client = self._sync_client, None
        if client is not None:
            client.close()

    async def aclose(self) -> None:
        """Close the underlying async SDK client (if it was created)."""
        with self._client_lock:
            client, self._async_client = self._async_client, None
        if client is not None:
            await client.close()

    # ------------------------------------------------------------------
    # Fallback engine
    # ------------------------------------------------------------------

    @property
    def _models(self) -> tuple[str, str]:
        return (self.primary_model, self.fallback_model)

    @staticmethod
    def _describe_failure(exc: BaseException) -> str:
        """Exception class + HTTP status (if any); never the api key."""
        description = type(exc).__name__
        status = getattr(exc, "status_code", None)
        if status is not None:
            description += f" (HTTP {status})"
        return description

    def _run_with_fallback(
        self,
        call: Callable[[str], _T],
        *,
        structured: bool,
        purpose: str,
    ) -> _T:
        failures: list[str] = []
        last_exc: BaseException | None = None
        models = list(dict.fromkeys(self._models))  # dedupe, keep order
        for index, model in enumerate(models):
            try:
                return call(model)
            except Exception as exc:  # noqa: BLE001 - classified below
                if not _is_fallback_trigger(exc, structured=structured):
                    raise
                last_exc = exc
                failures.append(f"{model}: {self._describe_failure(exc)}")
                if index + 1 < len(models):
                    logger.warning(
                        "LLM %s: model %s failed (%s), trying fallback model",
                        purpose,
                        model,
                        self._describe_failure(exc),
                    )
        raise LLMError(
            f"LLM {purpose} failed on all models: {'; '.join(failures)}"
        ) from last_exc

    async def _arun_with_fallback(
        self,
        call: Callable[[str], Awaitable[_T]],
        *,
        structured: bool,
        purpose: str,
    ) -> _T:
        failures: list[str] = []
        last_exc: BaseException | None = None
        models = list(dict.fromkeys(self._models))  # dedupe, keep order
        for index, model in enumerate(models):
            try:
                return await call(model)
            except Exception as exc:  # noqa: BLE001 - classified below
                if not _is_fallback_trigger(exc, structured=structured):
                    raise
                last_exc = exc
                failures.append(f"{model}: {self._describe_failure(exc)}")
                if index + 1 < len(models):
                    logger.warning(
                        "LLM %s: model %s failed (%s), trying fallback model",
                        purpose,
                        model,
                        self._describe_failure(exc),
                    )
        raise LLMError(
            f"LLM {purpose} failed on all models: {'; '.join(failures)}"
        ) from last_exc

    # ------------------------------------------------------------------
    # Single-attempt helpers (one model, one call)
    # ------------------------------------------------------------------

    @staticmethod
    def _response_format(schema_name: str, schema: dict[str, Any]) -> dict[str, Any]:
        return {
            "type": "json_schema",
            "json_schema": {"name": schema_name, "strict": True, "schema": schema},
        }

    @staticmethod
    def _extract_content(response: object, *, structured: bool) -> str:
        """Pull message content out of a response; raise UnusableResponseError
        when there are no choices or the content is empty (triggers fallback).
        """
        choices = getattr(response, "choices", None)
        if not choices:
            raise UnusableResponseError("LLM response contains no choices")
        content = choices[0].message.content
        if not isinstance(content, str) or not content.strip():
            raise UnusableResponseError("LLM returned an empty response")
        return content

    def _structured_once(
        self,
        model: str,
        messages: list[dict[str, str]],
        schema_name: str,
        schema: dict[str, Any],
        result_cls: type[_ModelT],
    ) -> _ModelT:
        response = self._client.chat.completions.create(
            model=model,
            messages=messages,
            response_format=self._response_format(schema_name, schema),
        )
        content = self._extract_content(response, structured=True)
        return result_cls.model_validate(json.loads(content))

    async def _astructured_once(
        self,
        model: str,
        messages: list[dict[str, str]],
        schema_name: str,
        schema: dict[str, Any],
        result_cls: type[_ModelT],
    ) -> _ModelT:
        response = await self._aclient.chat.completions.create(
            model=model,
            messages=messages,
            response_format=self._response_format(schema_name, schema),
        )
        content = self._extract_content(response, structured=True)
        return result_cls.model_validate(json.loads(content))

    def _plain_once(self, model: str, messages: list[dict[str, str]]) -> str:
        response = self._client.chat.completions.create(
            model=model, messages=messages
        )
        return self._extract_content(response, structured=False)

    async def _aplain_once(self, model: str, messages: list[dict[str, str]]) -> str:
        response = await self._aclient.chat.completions.create(
            model=model, messages=messages
        )
        return self._extract_content(response, structured=False)

    # ------------------------------------------------------------------
    # Prompt builders (shared by sync and async variants)
    # ------------------------------------------------------------------

    @staticmethod
    def _build_cleanup_messages(segments: list[dict]) -> list[dict[str, str]]:
        payload = [
            {
                "id": seg.get("id"),
                "speaker": seg.get("speaker") or "",
                "text": _pick_text(seg, ("raw_text", "text", "clean_text")),
            }
            for seg in segments
        ]
        system = (
            "Ты — редактор расшифровок деловых созвонов. Исправь транскрипт созвона: "
            "почини искажённые русские и казахские фразы и IT-жаргон "
            "(API, деплой, Kubernetes, бэклог, релиз и т. п.), убери слова-паразиты "
            "и повторы. Сохрани исходный язык каждой реплики (ru/kk/en) и её смысл, "
            "ничего не добавляй от себя."
        )
        user = (
            "Исправь расшифровку ниже. Верни строго JSON без пояснений в формате "
            '{"segments": [{"id": <int>, "clean_text": "<исправленный текст>"}]}; '
            "массив segments должен покрывать каждый входной id.\n\n"
            "Сегменты расшифровки (JSON):\n"
            + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        )
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    @classmethod
    def _build_live_messages(
        cls,
        transcript_tail: str,
        mode: str,
        custom_prompt: str | None,
    ) -> list[dict[str, str]]:
        if mode == "custom":
            if custom_prompt is None or not str(custom_prompt).strip():
                raise ValueError("mode 'custom' requires a non-empty custom_prompt")
            task = str(custom_prompt)
        elif mode == "missed":
            task = (
                "Кратко перескажи, что пользователь пропустил за последние минуты "
                "созвона: ключевые темы, вопросы и цифры."
            )
        elif mode == "suggest":
            task = (
                "Подскажи тезисы ответа пользователя на последний вопрос собеседника: "
                "2-4 кратких пункта."
            )
        else:
            raise ValueError(
                f"Unknown live mode: {mode!r}. "
                "Expected 'missed', 'suggest' or 'custom'."
            )
        system = (
            "Ты ассистент на деловом созвоне. Отвечай кратко и по делу на русском, "
            "опирайся только на транскрипт."
        )
        user = f"{task}\n\nТранскрипт (последние реплики созвона):\n{transcript_tail}"
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    @staticmethod
    def _build_summary_messages(transcript_text: str) -> list[dict[str, str]]:
        system = (
            "Ты — аналитик деловых встреч. Извлекай из расшифровки созвона "
            "структурированную информацию и возвращай строго JSON по заданной схеме."
        )
        user = (
            "Проанализируй расшифровку созвона и верни строго JSON: "
            "title — короткий осмысленный заголовок встречи; "
            "summary — краткое саммари из 3-6 предложений; "
            "decisions — список ключевых решений; "
            'action_items — список объектов {"owner", "task", "deadline"}, '
            "где deadline — дата в формате ISO (YYYY-MM-DD) или null, "
            'а если владелец задачи неясен, укажи owner="Неизвестно".\n\n'
            "Расшифровка созвона:\n"
            + transcript_text
        )
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    @staticmethod
    def _build_rag_messages(question: str, context_chunks: list[dict]) -> list[dict[str, str]]:
        blocks: list[str] = []
        for idx, chunk in enumerate(context_chunks, start=1):
            title = chunk.get("title") or "Без названия"
            date = chunk.get("date") or chunk.get("started_at") or "дата неизвестна"
            speaker = chunk.get("speaker") or ""
            text = _pick_text(chunk, ("text", "clean_text", "raw_text"))
            head = f"[{idx}] Встреча «{title}» ({date})"
            if speaker:
                head += f": {speaker}"
            blocks.append(f"{head}: {text}")
        context = "\n".join(blocks)
        system = (
            "Ты ассистент, который отвечает на вопросы по архиву деловых созвонов. "
            "Отвечай кратко и по делу на русском."
        )
        user = (
            "Ответь на вопрос, используя только приведённые фрагменты прошлых встреч. "
            "Обязательно указывай ссылки на источники в квадратных скобках [1], [2]. "
            "Если данных недостаточно — так и скажи.\n\n"
            "Фрагменты прошлых встреч:\n"
            + context
            + f"\n\nВопрос: {question}"
        )
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    # ------------------------------------------------------------------
    # Public sync API
    # ------------------------------------------------------------------

    def clean_transcript(self, segments: list[dict]) -> TranscriptCleanupResult:
        """Clean raw transcript segments via the LLM (structured output)."""
        # Only segments with integer ids are sent: the strict schema demands
        # integer ids, and coverage is validated against exactly this set.
        valid_segments = [
            seg
            for seg in (segments or [])
            if isinstance(seg, dict) and isinstance(seg.get("id"), int)
        ]
        if not valid_segments:
            return TranscriptCleanupResult(segments=[])
        input_ids = [seg["id"] for seg in valid_segments]
        messages = self._build_cleanup_messages(valid_segments)

        def call(model: str) -> TranscriptCleanupResult:
            result = self._structured_once(
                model,
                messages,
                "transcript_cleanup",
                TRANSCRIPT_CLEANUP_JSON_SCHEMA,
                TranscriptCleanupResult,
            )
            _validate_cleanup_coverage(result, input_ids)
            return result

        return self._run_with_fallback(
            call,
            structured=True,
            purpose="transcript cleanup",
        )

    def live_ask(
        self, transcript_tail: str, mode: str, custom_prompt: str | None = None
    ) -> str:
        """Answer a live in-call request ('missed' / 'suggest' / 'custom')."""
        messages = self._build_live_messages(transcript_tail, mode, custom_prompt)
        return self._run_with_fallback(
            lambda model: self._plain_once(model, messages),
            structured=False,
            purpose="live ask",
        )

    def summarize_meeting(self, transcript_text: str) -> MeetingSummaryResult:
        """Extract title, summary, decisions and action items (structured)."""
        messages = self._build_summary_messages(transcript_text)
        return self._run_with_fallback(
            lambda model: self._structured_once(
                model,
                messages,
                "meeting_summary",
                MEETING_SUMMARY_JSON_SCHEMA,
                MeetingSummaryResult,
            ),
            structured=True,
            purpose="meeting summary",
        )

    def rag_answer(self, question: str, context_chunks: list[dict]) -> str:
        """Answer a question over retrieved chunks of past meetings."""
        if not context_chunks:
            return _NOTHING_FOUND_MESSAGE
        messages = self._build_rag_messages(question, context_chunks)
        return self._run_with_fallback(
            lambda model: self._plain_once(model, messages),
            structured=False,
            purpose="rag answer",
        )

    # ------------------------------------------------------------------
    # Public async API
    # ------------------------------------------------------------------

    async def aclean_transcript(self, segments: list[dict]) -> TranscriptCleanupResult:
        # Only segments with integer ids are sent (see clean_transcript).
        valid_segments = [
            seg
            for seg in (segments or [])
            if isinstance(seg, dict) and isinstance(seg.get("id"), int)
        ]
        if not valid_segments:
            return TranscriptCleanupResult(segments=[])
        input_ids = [seg["id"] for seg in valid_segments]
        messages = self._build_cleanup_messages(valid_segments)

        async def call(model: str) -> TranscriptCleanupResult:
            result = await self._astructured_once(
                model,
                messages,
                "transcript_cleanup",
                TRANSCRIPT_CLEANUP_JSON_SCHEMA,
                TranscriptCleanupResult,
            )
            _validate_cleanup_coverage(result, input_ids)
            return result

        return await self._arun_with_fallback(
            call,
            structured=True,
            purpose="transcript cleanup",
        )

    async def alive_ask(
        self, transcript_tail: str, mode: str, custom_prompt: str | None = None
    ) -> str:
        messages = self._build_live_messages(transcript_tail, mode, custom_prompt)
        return await self._arun_with_fallback(
            lambda model: self._aplain_once(model, messages),
            structured=False,
            purpose="live ask",
        )

    async def asummarize_meeting(self, transcript_text: str) -> MeetingSummaryResult:
        messages = self._build_summary_messages(transcript_text)
        return await self._arun_with_fallback(
            lambda model: self._astructured_once(
                model,
                messages,
                "meeting_summary",
                MEETING_SUMMARY_JSON_SCHEMA,
                MeetingSummaryResult,
            ),
            structured=True,
            purpose="meeting summary",
        )

    async def arag_answer(self, question: str, context_chunks: list[dict]) -> str:
        if not context_chunks:
            return _NOTHING_FOUND_MESSAGE
        messages = self._build_rag_messages(question, context_chunks)
        return await self._arun_with_fallback(
            lambda model: self._aplain_once(model, messages),
            structured=False,
            purpose="rag answer",
        )

    def embed_texts(
        self, texts: list[str], model: str = "text-embedding-3-small"
    ) -> list[list[float]] | None:
        """Best-effort embeddings via OpenAI-compatible /v1/embeddings."""
        clean_texts = [t.strip() for t in texts if isinstance(t, str) and t.strip()]
        if not clean_texts:
            return []
        try:
            response = self._sync_client.embeddings.create(
                model=model,
                input=clean_texts,
            )
            data = getattr(response, "data", None) or []
            return [list(item.embedding) for item in data]
        except Exception as exc:  # noqa: BLE001 - optional semantic search
            logger.debug("Embeddings unavailable: %s", type(exc).__name__)
            return None

    def generate_follow_up(
        self,
        transcript: str,
        *,
        summary: str | None = None,
        action_items: list[dict[str, Any]] | None = None,
        fmt: str = "telegram",
    ) -> str:
        """Generate a ready-to-send follow-up message for Telegram, Slack, or Email."""
        format_guides = {
            "telegram": "Краткое структурированное сообщение для Telegram (эмодзи-маркеры, без длинных таблиц).",
            "slack": "Чёткое сообщение для Slack (секции *Итоги*, *Решения*, *Задачи*, буллеты).",
            "email": "Деловое follow-up письмо (Тема: ..., приветствие, ключевые итоги, список задач со сроками).",
        }
        guide = format_guides.get(fmt.lower(), format_guides["telegram"])
        items_text = "\n".join(
            f"- {it.get('owner') or 'Ответственный'}: {it.get('task') or ''} (срок: {it.get('deadline') or 'не указан'})"
            for it in (action_items or [])
        )
        user_content = (
            f"Формат: {guide}\n\n"
            f"Саммари:\n{summary or '—'}\n\n"
            f"Задачи:\n{items_text or '—'}\n\n"
            f"Транскрипт (фрагмент):\n{transcript[:6000]}"
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "Ты помощник по итогам созвонов. Составь готовое к отправке follow-up сообщение "
                    "на языке встречи (обычно русском), опираясь только на факты из контекста."
                ),
            },
            {"role": "user", "content": user_content},
        ]
        return self._run_with_fallback(
            lambda model: self._plain_once(model, messages),
            structured=False,
            purpose="follow-up generation",
        )

    def proactive_hint(self, transcript_tail: str) -> str | None:
        """Return a brief proactive hint if there is an unanswered question or risk, else None."""
        if not (transcript_tail or "").strip():
            return None
        messages = [
            {
                "role": "system",
                "content": (
                    "Ты тихий ИИ-суфлёр на созвоне. Проанализируй последние реплики. "
                    "Если собеседник задал прямой вопрос, на который пользователь ещё не ответил, "
                    "или возникла важная договорённость/риск — дай 1 короткую подсказку (до 2 предложений). "
                    "Если ничего срочного нет — верни ровно слово NONE."
                ),
            },
            {"role": "user", "content": transcript_tail},
        ]
        raw = self._run_with_fallback(
            lambda model: self._plain_once(model, messages),
            structured=False,
            purpose="proactive hint",
        ).strip()
        if not raw or raw.upper() == "NONE" or raw.upper().startswith("NONE."):
            return None
        return raw

    def extract_entities(self, transcript_text: str) -> MeetingEntities:
        """Extract deadlines, budgets/numbers, people, and links/services from a transcript."""
        if not (transcript_text or "").strip():
            return MeetingEntities()
        schema: dict[str, Any] = {
            "type": "object",
            "properties": {
                "deadlines": {"type": "array", "items": {"type": "string"}},
                "budgets": {"type": "array", "items": {"type": "string"}},
                "people": {"type": "array", "items": {"type": "string"}},
                "links_services": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["deadlines", "budgets", "people", "links_services"],
            "additionalProperties": False,
        }
        messages = [
            {
                "role": "system",
                "content": (
                    "Извлеки из транскрипта встречи ключевые сущности: сроки/даты (deadlines), "
                    "бюджеты/суммы/метрики (budgets), упомянутых людей/роли (people) и сервисы/ссылки (links_services). "
                    "Если чего-то нет — верни пустой массив."
                ),
            },
            {"role": "user", "content": transcript_text[:12000]},
        ]
        return self._run_with_fallback(
            lambda model: self._structured_once(
                model, messages, "meeting_entities", schema, MeetingEntities
            ),
            structured=True,
            purpose="extract entities",
        )
