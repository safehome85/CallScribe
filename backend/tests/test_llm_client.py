"""Tests for app.llm_client (no network: OpenAI SDK is mocked)."""

from __future__ import annotations

import json
import logging
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import openai
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app.llm_client as llm_client_module  # noqa: E402
from app.llm_client import (  # noqa: E402
    MEETING_SUMMARY_JSON_SCHEMA,
    TRANSCRIPT_CLEANUP_JSON_SCHEMA,
    ActionItem,
    CleanedSegment,
    LLMConfigError,
    LLMError,
    MeetingSummaryResult,
    SmallAIClient,
    TranscriptCleanupResult,
)

_ENV_VARS = (
    "SMALL_API_KEY",
    "SMALL_BASE_URL",
    "SMALL_PRIMARY_MODEL",
    "SMALL_FALLBACK_MODEL",
)

_GATEWAY_URL = "https://gateway.example/v1/chat/completions"


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _ENV_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture()
def patched_openai(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Patch OpenAI/AsyncOpenAI symbols inside app.llm_client with mocks."""
    sync_cls = MagicMock(name="OpenAI")
    async_cls = MagicMock(name="AsyncOpenAI")
    monkeypatch.setattr(llm_client_module, "OpenAI", sync_cls)
    monkeypatch.setattr(llm_client_module, "AsyncOpenAI", async_cls)
    return SimpleNamespace(sync_cls=sync_cls, async_cls=async_cls)


def make_client(**kwargs) -> SmallAIClient:
    return SmallAIClient(api_key="test-key", **kwargs)


def api_response(content: str) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


def sync_create(mocked: SimpleNamespace) -> MagicMock:
    return mocked.sync_cls.return_value.chat.completions.create


def status_error(error_cls: type, status_code: int) -> openai.APIStatusError:
    request = httpx.Request("POST", _GATEWAY_URL)
    response = httpx.Response(status_code, request=request)
    return error_cls(f"HTTP {status_code}", response=response, body=None)


def timeout_error() -> openai.APITimeoutError:
    return openai.APITimeoutError(request=httpx.Request("POST", _GATEWAY_URL))


def connection_error() -> openai.APIConnectionError:
    return openai.APIConnectionError(request=httpx.Request("POST", _GATEWAY_URL))


def summary_payload() -> dict:
    return {
        "title": "Планирование спринта",
        "summary": "Обсудили миграцию и релиз.",
        "decisions": ["Переходим на PostgreSQL"],
        "action_items": [
            {"owner": "Вы", "task": "Подготовить миграцию", "deadline": "2026-12-20"},
            {"owner": "Неизвестно", "task": "Уточнить сроки", "deadline": None},
        ],
    }


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def test_missing_api_key_raises_config_error() -> None:
    with pytest.raises(LLMConfigError, match="SMALL_API_KEY"):
        SmallAIClient()
    with pytest.raises(LLMConfigError, match="SMALL_API_KEY"):
        SmallAIClient(api_key="   ")


def test_default_config_values(patched_openai: SimpleNamespace) -> None:
    client = SmallAIClient(api_key="k")
    assert client.base_url == "https://ai.skiftrade.kz/v1"
    assert client.primary_model == "vllm/deepseek-latest"
    assert client.fallback_model == "vllm/glm-latest"
    assert client.timeout == 60.0


def test_config_resolved_from_env(
    monkeypatch: pytest.MonkeyPatch, patched_openai: SimpleNamespace
) -> None:
    monkeypatch.setenv("SMALL_API_KEY", "env-key")
    monkeypatch.setenv("SMALL_BASE_URL", "https://env-gateway.example/v1")
    monkeypatch.setenv("SMALL_PRIMARY_MODEL", "env/primary")
    monkeypatch.setenv("SMALL_FALLBACK_MODEL", "env/fallback")

    client = SmallAIClient()

    assert client.base_url == "https://env-gateway.example/v1"
    assert client.primary_model == "env/primary"
    assert client.fallback_model == "env/fallback"
    sync_create(patched_openai).return_value = api_response("ok")
    client.live_ask("хвост", "missed")
    assert patched_openai.sync_cls.call_args.kwargs["api_key"] == "env-key"


def test_explicit_args_override_env(
    monkeypatch: pytest.MonkeyPatch, patched_openai: SimpleNamespace
) -> None:
    monkeypatch.setenv("SMALL_API_KEY", "env-key")
    monkeypatch.setenv("SMALL_BASE_URL", "https://env-gateway.example/v1")

    client = SmallAIClient(api_key="explicit-key", base_url="https://x.example/v1")

    assert client.base_url == "https://x.example/v1"
    sync_create(patched_openai).return_value = api_response("ok")
    client.live_ask("хвост", "missed")
    assert patched_openai.sync_cls.call_args.kwargs["api_key"] == "explicit-key"


def test_sync_client_is_lazy_and_uses_no_sdk_retries(
    patched_openai: SimpleNamespace,
) -> None:
    client = SmallAIClient(api_key="k")
    patched_openai.sync_cls.assert_not_called()  # not created at __init__

    sync_create(patched_openai).return_value = api_response("ok")
    client.live_ask("хвост", "missed")

    patched_openai.sync_cls.assert_called_once()
    kwargs = patched_openai.sync_cls.call_args.kwargs
    assert kwargs["api_key"] == "k"
    assert kwargs["base_url"] == "https://ai.skiftrade.kz/v1"
    assert kwargs["timeout"] == 60.0
    assert kwargs["max_retries"] == 0


def test_sync_usage_never_creates_async_client(patched_openai: SimpleNamespace) -> None:
    sync_create(patched_openai).return_value = api_response("ok")
    client = SmallAIClient(api_key="k")
    client.live_ask("хвост", "missed")
    patched_openai.async_cls.assert_not_called()


# ---------------------------------------------------------------------------
# Structured output parsing
# ---------------------------------------------------------------------------


def test_clean_transcript_parses_structured_output(
    patched_openai: SimpleNamespace,
) -> None:
    client = make_client()
    payload = {
        "segments": [
            {"id": 1, "clean_text": "Почищенный текст про API"},
            {"id": 2, "clean_text": "Бүгін деплой жоспарамыз"},
        ]
    }
    sync_create(patched_openai).return_value = api_response(
        json.dumps(payload, ensure_ascii=False)
    )

    result = client.clean_transcript(
        [
            {"id": 1, "speaker": "Вы", "raw_text": "эээ ну там API упало"},
            {"id": 2, "speaker": "Собеседник", "text": "бүгін деплой"},
        ]
    )

    assert isinstance(result, TranscriptCleanupResult)
    assert isinstance(result.segments[0], CleanedSegment)
    assert result.segments[0].id == 1
    assert result.segments[0].clean_text == "Почищенный текст про API"
    assert result.segments[1].clean_text == "Бүгін деплой жоспарамыз"


def test_summarize_meeting_parses_result_and_deadline_none(
    patched_openai: SimpleNamespace,
) -> None:
    client = make_client()
    sync_create(patched_openai).return_value = api_response(
        json.dumps(summary_payload(), ensure_ascii=False)
    )

    result = client.summarize_meeting("полная расшифровка созвона")

    assert isinstance(result, MeetingSummaryResult)
    assert result.title == "Планирование спринта"
    assert result.summary == "Обсудили миграцию и релиз."
    assert result.decisions == ["Переходим на PostgreSQL"]
    assert isinstance(result.action_items[0], ActionItem)
    assert result.action_items[0].deadline == "2026-12-20"
    assert result.action_items[1].deadline is None


def test_structured_calls_use_strict_json_schema(
    patched_openai: SimpleNamespace,
) -> None:
    client = make_client()
    create = sync_create(patched_openai)

    create.return_value = api_response(
        json.dumps({"segments": [{"id": 1, "clean_text": "ok"}]})
    )
    client.clean_transcript([{"id": 1, "speaker": "Вы", "raw_text": "текст"}])
    create.assert_called_once()
    fmt = create.call_args.kwargs["response_format"]
    assert fmt["type"] == "json_schema"
    assert fmt["json_schema"]["strict"] is True
    assert fmt["json_schema"]["name"] == "transcript_cleanup"
    cleanup_schema = fmt["json_schema"]["schema"]
    assert cleanup_schema["additionalProperties"] is False
    assert set(cleanup_schema["required"]) == {"segments"}
    segment_schema = cleanup_schema["properties"]["segments"]["items"]
    assert set(segment_schema["required"]) == {"id", "clean_text"}

    create.reset_mock()
    create.return_value = api_response(json.dumps(summary_payload(), ensure_ascii=False))
    client.summarize_meeting("текст")
    fmt = create.call_args.kwargs["response_format"]
    assert fmt["type"] == "json_schema"
    assert fmt["json_schema"]["strict"] is True
    assert fmt["json_schema"]["name"] == "meeting_summary"
    summary_schema = fmt["json_schema"]["schema"]
    assert summary_schema["additionalProperties"] is False
    assert set(summary_schema["required"]) == {
        "title",
        "summary",
        "decisions",
        "action_items",
    }
    action_schema = summary_schema["properties"]["action_items"]["items"]
    assert set(action_schema["required"]) == {"owner", "task", "deadline"}
    assert action_schema["properties"]["deadline"]["type"] == ["string", "null"]


# ---------------------------------------------------------------------------
# Fallback engine
# ---------------------------------------------------------------------------


def test_fallback_on_500_switches_to_fallback_model(
    patched_openai: SimpleNamespace,
) -> None:
    client = SmallAIClient(
        api_key="k", primary_model="t/primary", fallback_model="t/fallback"
    )
    create = sync_create(patched_openai)
    create.side_effect = [
        status_error(openai.InternalServerError, 500),
        api_response(
            json.dumps({"segments": [{"id": 1, "clean_text": "восстановлено"}]}, ensure_ascii=False)
        ),
    ]

    result = client.clean_transcript([{"id": 1, "speaker": "Вы", "raw_text": "упало"}])

    assert result.segments[0].clean_text == "восстановлено"
    assert create.call_count == 2
    assert create.call_args_list[0].kwargs["model"] == "t/primary"
    assert create.call_args_list[1].kwargs["model"] == "t/fallback"


@pytest.mark.parametrize(
    ("make_exc", "label"),
    [
        (lambda: status_error(openai.RateLimitError, 429), "429"),
        (lambda: status_error(openai.InternalServerError, 503), "503"),
        (lambda: timeout_error(), "timeout"),
        (lambda: connection_error(), "connection"),
    ],
    ids=["429", "503", "timeout", "connection"],
)
def test_fallback_on_retryable_errors(
    patched_openai: SimpleNamespace, make_exc, label: str
) -> None:
    client = SmallAIClient(
        api_key="k", primary_model="t/primary", fallback_model="t/fallback"
    )
    create = sync_create(patched_openai)
    create.side_effect = [make_exc(), api_response("готово")]

    answer = client.live_ask("хвост транскрипта", "missed")

    assert answer == "готово"
    assert create.call_count == 2
    assert create.call_args_list[0].kwargs["model"] == "t/primary"
    assert create.call_args_list[1].kwargs["model"] == "t/fallback"


def test_no_fallback_on_400_bad_request(patched_openai: SimpleNamespace) -> None:
    client = SmallAIClient(
        api_key="k", primary_model="t/primary", fallback_model="t/fallback"
    )
    create = sync_create(patched_openai)
    create.side_effect = status_error(openai.BadRequestError, 400)

    with pytest.raises(openai.BadRequestError):
        client.summarize_meeting("текст")

    assert create.call_count == 1


def test_llm_error_when_both_models_fail(patched_openai: SimpleNamespace) -> None:
    client = SmallAIClient(
        api_key="k", primary_model="t/primary", fallback_model="t/fallback"
    )
    create = sync_create(patched_openai)
    create.side_effect = [
        status_error(openai.RateLimitError, 429),
        status_error(openai.RateLimitError, 429),
    ]

    with pytest.raises(LLMError) as excinfo:
        client.summarize_meeting("текст")

    message = str(excinfo.value)
    assert "t/primary" in message
    assert "t/fallback" in message
    assert "RateLimitError" in message


@pytest.mark.parametrize(
    ("bad_content", "label"),
    [
        ("это не json{", "not-json"),
        (json.dumps({"segments": [{"id": "один", "clean_text": "x"}]}), "schema-mismatch"),
    ],
    ids=["not-json", "schema-mismatch"],
)
def test_fallback_on_unparseable_structured_output(
    patched_openai: SimpleNamespace, bad_content: str, label: str
) -> None:
    client = SmallAIClient(
        api_key="k", primary_model="t/primary", fallback_model="t/fallback"
    )
    create = sync_create(patched_openai)
    create.side_effect = [
        api_response(bad_content),
        api_response(
            json.dumps({"segments": [{"id": 1, "clean_text": "ок"}]}, ensure_ascii=False)
        ),
    ]

    result = client.clean_transcript([{"id": 1, "speaker": "Вы", "raw_text": "текст"}])

    assert result.segments[0].clean_text == "ок"
    assert create.call_count == 2


# ---------------------------------------------------------------------------
# Security: api key never leaks
# ---------------------------------------------------------------------------


def test_api_key_never_leaks(patched_openai: SimpleNamespace, caplog) -> None:
    secret = "sk-secret-test-key-123"
    client = SmallAIClient(
        api_key=secret, primary_model="t/primary", fallback_model="t/fallback"
    )
    create = sync_create(patched_openai)
    create.side_effect = [
        status_error(openai.RateLimitError, 429),
        status_error(openai.RateLimitError, 429),
    ]

    with caplog.at_level(logging.DEBUG):  # root logger: SDK loggers included
        with pytest.raises(LLMError) as excinfo:
            client.summarize_meeting("текст")

    formatted_tb = "".join(traceback.format_exception(excinfo.value))
    assert secret not in caplog.text
    assert secret not in str(excinfo.value)
    assert secret not in formatted_tb
    assert secret not in repr(client)
    assert secret not in str(client)


# ---------------------------------------------------------------------------
# live_ask
# ---------------------------------------------------------------------------


def test_live_ask_validates_mode() -> None:
    client = SmallAIClient(api_key="k")
    with pytest.raises(ValueError):
        client.live_ask("транскрипт", "unknown-mode")
    with pytest.raises(ValueError, match="custom_prompt"):
        client.live_ask("транскрипт", "custom")


def test_live_ask_custom_prompt_in_messages(patched_openai: SimpleNamespace) -> None:
    client = make_client()
    create = sync_create(patched_openai)
    create.return_value = api_response("Рисков два: миграция и релиз.")

    answer = client.live_ask(
        "хвост транскрипта", "custom", custom_prompt="Какие риски деплоя?"
    )

    assert answer == "Рисков два: миграция и релиз."
    create.assert_called_once()
    kwargs = create.call_args.kwargs
    assert "response_format" not in kwargs  # plain-text answer
    messages = kwargs["messages"]
    assert messages[0]["role"] == "system"
    assert "Какие риски деплоя?" in messages[-1]["content"]
    assert "хвост транскрипта" in messages[-1]["content"]


# ---------------------------------------------------------------------------
# rag_answer
# ---------------------------------------------------------------------------


def test_rag_answer_empty_context_short_circuits(
    patched_openai: SimpleNamespace,
) -> None:
    client = SmallAIClient(api_key="k")

    answer = client.rag_answer("Что решили по миграции?", [])

    assert "ничего не найдено" in answer
    sync_create(patched_openai).assert_not_called()


def test_rag_answer_includes_question_and_numbered_context(
    patched_openai: SimpleNamespace,
) -> None:
    client = make_client()
    create = sync_create(patched_openai)
    create.return_value = api_response("Переходим на PostgreSQL [1].")

    chunks = [
        {
            "meeting_id": "m1",
            "title": "Планирование",
            "started_at": "2026-12-01T10:00:00+00:00",
            "speaker": "Вы",
            "text": "Переходим на PostgreSQL",
        },
        {
            "meeting_id": "m2",
            "title": "Ретро",
            "date": "2026-12-05",
            "speaker": "Собеседник",
            "clean_text": "Релиз переносим",
        },
    ]
    answer = client.rag_answer("Что решили про базу?", chunks)

    assert answer == "Переходим на PostgreSQL [1]."
    content = create.call_args.kwargs["messages"][-1]["content"]
    assert "Что решили про базу?" in content
    assert (
        "[1] Встреча «Планирование» (2026-12-01T10:00:00+00:00): Вы: Переходим на PostgreSQL"
        in content
    )
    assert "[2] Встреча «Ретро» (2026-12-05): Собеседник: Релиз переносим" in content


# ---------------------------------------------------------------------------
# Async API
# ---------------------------------------------------------------------------


async def test_alive_ask_fallback_uses_async_client(
    patched_openai: SimpleNamespace,
) -> None:
    client = SmallAIClient(
        api_key="k", primary_model="t/primary", fallback_model="t/fallback"
    )
    acreate = AsyncMock(
        side_effect=[status_error(openai.RateLimitError, 429), api_response("краткое резюме")]
    )
    patched_openai.async_cls.return_value.chat.completions.create = acreate

    answer = await client.alive_ask("хвост транскрипта", "missed")

    assert answer == "краткое резюме"
    assert acreate.await_count == 2
    assert acreate.call_args_list[0].kwargs["model"] == "t/primary"
    assert acreate.call_args_list[1].kwargs["model"] == "t/fallback"
    patched_openai.sync_cls.assert_not_called()


async def test_async_client_created_lazily(patched_openai: SimpleNamespace) -> None:
    patched_openai.async_cls.return_value.chat.completions.create = AsyncMock(
        return_value=api_response("ok")
    )
    client = SmallAIClient(
        api_key="k", primary_model="t/primary", fallback_model="t/fallback"
    )
    patched_openai.async_cls.assert_not_called()
    patched_openai.sync_cls.assert_not_called()

    answer = await client.alive_ask("хвост", "missed")

    assert answer == "ok"
    patched_openai.async_cls.assert_called_once()


async def test_asummarize_meeting_parses_structured_output(
    patched_openai: SimpleNamespace,
) -> None:
    client = make_client()
    patched_openai.async_cls.return_value.chat.completions.create = AsyncMock(
        return_value=api_response(json.dumps(summary_payload(), ensure_ascii=False))
    )

    result = await client.asummarize_meeting("транскрипт")

    assert isinstance(result, MeetingSummaryResult)
    assert result.action_items[1].deadline is None


async def test_aclean_transcript_coverage_mismatch_triggers_fallback(
    patched_openai: SimpleNamespace,
) -> None:
    client = SmallAIClient(
        api_key="k", primary_model="t/primary", fallback_model="t/fallback"
    )
    bad = json.dumps({"segments": [{"id": 1, "clean_text": "ok"}]}, ensure_ascii=False)
    good = json.dumps(
        {"segments": [{"id": 1, "clean_text": "a"}, {"id": 2, "clean_text": "б"}]},
        ensure_ascii=False,
    )
    acreate = AsyncMock(side_effect=[api_response(bad), api_response(good)])
    patched_openai.async_cls.return_value.chat.completions.create = acreate

    result = await client.aclean_transcript(
        [
            {"id": 1, "speaker": "Вы", "raw_text": "один"},
            {"id": 2, "speaker": "Собеседник", "raw_text": "два"},
        ]
    )

    assert {s.id for s in result.segments} == {1, 2}
    assert acreate.await_count == 2


# ---------------------------------------------------------------------------
# Extended fallback classification (review findings)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("status", [408, 500, 501, 505, 522])
def test_fallback_on_all_retryable_statuses(
    patched_openai: SimpleNamespace, status: int
) -> None:
    client = SmallAIClient(
        api_key="k", primary_model="t/primary", fallback_model="t/fallback"
    )
    create = sync_create(patched_openai)
    if status >= 500:
        first = status_error(openai.InternalServerError, status)
    else:
        first = status_error(openai.APIStatusError, status)
    create.side_effect = [first, api_response("готово")]

    assert client.live_ask("хвост", "missed") == "готово"
    assert create.call_count == 2
    assert create.call_args_list[1].kwargs["model"] == "t/fallback"


@pytest.mark.parametrize(
    ("error_cls", "status"),
    [
        (openai.BadRequestError, 400),
        (openai.AuthenticationError, 401),
        (openai.PermissionDeniedError, 403),
    ],
    ids=["400", "401", "403"],
)
def test_no_fallback_on_client_errors(
    patched_openai: SimpleNamespace, error_cls: type, status: int
) -> None:
    client = SmallAIClient(
        api_key="k", primary_model="t/primary", fallback_model="t/fallback"
    )
    create = sync_create(patched_openai)
    create.side_effect = status_error(error_cls, status)

    with pytest.raises(error_cls):
        client.live_ask("хвост", "missed")
    assert create.call_count == 1


def test_fallback_on_empty_plain_response(patched_openai: SimpleNamespace) -> None:
    client = SmallAIClient(
        api_key="k", primary_model="t/primary", fallback_model="t/fallback"
    )
    create = sync_create(patched_openai)
    create.side_effect = [api_response("   "), api_response("готово")]

    assert client.live_ask("хвост", "missed") == "готово"
    assert create.call_count == 2


def empty_choices_response() -> SimpleNamespace:
    return SimpleNamespace(choices=[])


@pytest.mark.parametrize(
    "bad_response",
    [api_response(""), empty_choices_response()],
    ids=["empty-content", "empty-choices"],
)
def test_fallback_on_unusable_structured_response(
    patched_openai: SimpleNamespace, bad_response: SimpleNamespace
) -> None:
    client = SmallAIClient(
        api_key="k", primary_model="t/primary", fallback_model="t/fallback"
    )
    create = sync_create(patched_openai)
    create.side_effect = [
        bad_response,
        api_response(
            json.dumps(
                {
                    "title": "t",
                    "summary": "s",
                    "decisions": [],
                    "action_items": [],
                },
                ensure_ascii=False,
            )
        ),
    ]

    result = client.summarize_meeting("текст")

    assert result.title == "t"
    assert create.call_count == 2


# ---------------------------------------------------------------------------
# clean_transcript coverage validation
# ---------------------------------------------------------------------------


def test_clean_transcript_missing_ids_trigger_fallback(
    patched_openai: SimpleNamespace,
) -> None:
    client = SmallAIClient(
        api_key="k", primary_model="t/primary", fallback_model="t/fallback"
    )
    create = sync_create(patched_openai)
    create.side_effect = [
        api_response(json.dumps({"segments": [{"id": 1, "clean_text": "а"}]})),
        api_response(
            json.dumps(
                {
                    "segments": [
                        {"id": 1, "clean_text": "а"},
                        {"id": 2, "clean_text": "б"},
                    ]
                }
            )
        ),
    ]

    result = client.clean_transcript(
        [
            {"id": 1, "speaker": "Вы", "raw_text": "а"},
            {"id": 2, "speaker": "Собеседник", "raw_text": "б"},
        ]
    )

    assert {s.id for s in result.segments} == {1, 2}
    assert create.call_count == 2


def test_clean_transcript_duplicate_ids_trigger_fallback(
    patched_openai: SimpleNamespace,
) -> None:
    client = SmallAIClient(
        api_key="k", primary_model="t/primary", fallback_model="t/fallback"
    )
    create = sync_create(patched_openai)
    create.side_effect = [
        api_response(
            json.dumps(
                {
                    "segments": [
                        {"id": 1, "clean_text": "а"},
                        {"id": 1, "clean_text": "дубль"},
                    ]
                }
            )
        ),
        api_response(json.dumps({"segments": [{"id": 1, "clean_text": "а"}]})),
    ]

    result = client.clean_transcript([{"id": 1, "raw_text": "а"}])

    assert [s.id for s in result.segments] == [1]
    assert create.call_count == 2


def test_clean_transcript_both_models_lose_ids_raises_llm_error(
    patched_openai: SimpleNamespace,
) -> None:
    client = SmallAIClient(
        api_key="k", primary_model="t/primary", fallback_model="t/fallback"
    )
    create = sync_create(patched_openai)
    create.side_effect = [
        api_response(json.dumps({"segments": []})),
        api_response(json.dumps({"segments": [{"id": 1, "clean_text": "а"}]})),
    ]

    with pytest.raises(LLMError):
        client.clean_transcript(
            [{"id": 1, "raw_text": "а"}, {"id": 2, "raw_text": "б"}]
        )
    assert create.call_count == 2


def test_clean_transcript_empty_input_short_circuits(
    patched_openai: SimpleNamespace,
) -> None:
    client = make_client()

    result = client.clean_transcript([])

    assert result.segments == []
    sync_create(patched_openai).assert_not_called()


def test_json_schemas_match_pydantic_models() -> None:
    assert set(MEETING_SUMMARY_JSON_SCHEMA["properties"]) == set(
        MeetingSummaryResult.model_fields
    )
    assert set(TRANSCRIPT_CLEANUP_JSON_SCHEMA["properties"]) == set(
        TranscriptCleanupResult.model_fields
    )
    action_schema = MEETING_SUMMARY_JSON_SCHEMA["properties"]["action_items"]["items"]
    assert set(action_schema["properties"]) == set(ActionItem.model_fields)
    segment_schema = TRANSCRIPT_CLEANUP_JSON_SCHEMA["properties"]["segments"]["items"]
    assert set(segment_schema["properties"]) == set(CleanedSegment.model_fields)


def test_clean_transcript_foreign_ids_trigger_fallback(
    patched_openai: SimpleNamespace,
) -> None:
    """Model returned an id that was never in the input -> fallback."""
    client = SmallAIClient(
        api_key="k", primary_model="t/primary", fallback_model="t/fallback"
    )
    create = sync_create(patched_openai)
    create.side_effect = [
        api_response(json.dumps({"segments": [{"id": 99, "clean_text": "чужой"}]})),
        api_response(json.dumps({"segments": [{"id": 1, "clean_text": "свой"}]})),
    ]

    result = client.clean_transcript([{"id": 1, "raw_text": "текст"}])

    assert [s.id for s in result.segments] == [1]
    assert create.call_count == 2


def test_clean_transcript_non_int_ids_are_dropped(
    patched_openai: SimpleNamespace,
) -> None:
    """Segments without integer ids are excluded from the LLM payload."""
    client = make_client()
    create = sync_create(patched_openai)
    create.return_value = api_response(
        json.dumps({"segments": [{"id": 1, "clean_text": "ок"}]})
    )

    result = client.clean_transcript(
        [
            {"id": 1, "raw_text": "с id"},
            {"id": "1", "raw_text": "строковый id"},
            {"raw_text": "без id"},
        ]
    )

    assert [s.id for s in result.segments] == [1]
    payload = json.loads(
        create.call_args.kwargs["messages"][-1]["content"].split("(JSON):\n", 1)[1]
    )
    assert len(payload) == 1
    assert payload[0]["id"] == 1


def test_clean_transcript_only_non_int_ids_short_circuits(
    patched_openai: SimpleNamespace,
) -> None:
    client = make_client()

    result = client.clean_transcript([{"id": "x", "raw_text": "текст"}])

    assert result.segments == []
    sync_create(patched_openai).assert_not_called()


def test_same_primary_and_fallback_model_called_once(
    patched_openai: SimpleNamespace,
) -> None:
    client = SmallAIClient(api_key="k", primary_model="t/same", fallback_model="t/same")
    create = sync_create(patched_openai)
    create.side_effect = status_error(openai.RateLimitError, 429)

    with pytest.raises(LLMError):
        client.live_ask("хвост", "missed")
    assert create.call_count == 1


def test_llm_error_chains_last_exception_and_reports_status(
    patched_openai: SimpleNamespace,
) -> None:
    client = SmallAIClient(
        api_key="k", primary_model="t/primary", fallback_model="t/fallback"
    )
    create = sync_create(patched_openai)
    create.side_effect = [
        status_error(openai.RateLimitError, 429),
        timeout_error(),
    ]

    with pytest.raises(LLMError) as excinfo:
        client.live_ask("хвост", "missed")

    assert isinstance(excinfo.value.__cause__, openai.APITimeoutError)
    assert "(HTTP 429)" in str(excinfo.value)


def test_close_closes_sync_client_and_is_noop_before_creation(
    patched_openai: SimpleNamespace,
) -> None:
    client = SmallAIClient(api_key="k")
    client.close()  # no-op: client never created
    patched_openai.sync_cls.assert_not_called()

    sync_create(patched_openai).return_value = api_response("ok")
    client.live_ask("хвост", "missed")
    client.close()
    patched_openai.sync_cls.return_value.close.assert_called_once()
    # After close() a new client is created lazily on the next call.
    client.live_ask("хвост", "missed")
    assert patched_openai.sync_cls.call_count == 2


async def test_aclose_closes_async_client(patched_openai: SimpleNamespace) -> None:
    client = SmallAIClient(api_key="k")
    patched_openai.async_cls.return_value.chat.completions.create = AsyncMock(
        return_value=api_response("ok")
    )
    patched_openai.async_cls.return_value.close = AsyncMock()
    await client.alive_ask("хвост", "missed")
    await client.aclose()
    patched_openai.async_cls.return_value.close.assert_awaited_once()


def test_json_schemas_types_match_pydantic_models() -> None:
    action_schema = MEETING_SUMMARY_JSON_SCHEMA["properties"]["action_items"]["items"]
    assert action_schema["properties"]["deadline"]["type"] == ["string", "null"]
    assert action_schema["properties"]["owner"]["type"] == "string"
    segment_schema = TRANSCRIPT_CLEANUP_JSON_SCHEMA["properties"]["segments"]["items"]
    assert segment_schema["properties"]["id"]["type"] == "integer"
    assert segment_schema["properties"]["clean_text"]["type"] == "string"
