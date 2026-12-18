# CallScribe — Полный контекст проекта для ИИ-агентов (`AGENTS.md`)

Этот файл содержит всю архитектуру, контракты API, структуру файлов, зависимости и критические технические нюансы проекта **CallScribe**, чтобы любой ИИ-агент мог сразу подключиться к работе без потери контекста.

---

## 1. Назначение проекта
**CallScribe** — локальный (local-first) ИИ-диктофон для macOS (Apple Silicon), созданный как приватная и бесплатная альтернатива Twinmind / Anarlog:
- Записывает созвоны (Zoom, Google Meet, Telegram, Teams, Slack) **без подключения ботов** и без виртуальных аудиодрайверов.
- Разделяет каналы в реальном времени: **Микрофон (`0x01`) → «Вы»**, **Системный звук (`0x02`) → «Собеседник»**.
- Транскрибирует речь **полностью локально** на Apple Silicon (`mlx-whisper`, `whisper-large-v3-turbo`), с поддержкой **русского, казахского (`ru↔kk`) и IT-жаргона**.
- Весь ИИ-анализ (живые подсказки в HUD, очистка терминов, саммари, Action Items, RAG-чат по прошлым созвонам) идёт через **Small AI SDK** (`https://ai.skiftrade.kz/v1`).

---

## 2. Структура папки проекта (`<repo-root>`)

Всё необходимое (код, зависимости, виртуальное окружение, сборка `.app`) собрано внутри одной директории:

```text
callscribe/
├── AGENTS.md                        # Этот файл (полный контекст для ИИ)
├── README.md                        # Инструкция по запуску и тестам
├── spec.md                          # Исходная спецификация (схема БД, API, UX)
├── docs/
│   └── implementation_plan.md       # План внедрения (Waves 1–4)
├── .env.example                     # Шаблон переменных окружения (без секретов)
├── build_app.sh                     # Сборка release-бинарника и упаковка в dist/CallScribe.app
├── dist/
│   └── CallScribe.app/              # Готовый подписанный macOS .app-бандл (Info.plist + бинарник)
├── backend/                         # Python 3.13 (.venv) FastAPI + mlx-whisper + SQLite + LLM
│   ├── .venv/                       # Локальное виртуальное окружение (uv) с установленным mlx-whisper
│   ├── pyproject.toml               # Зависимости (extra: mlx, dev: pytest/pytest-asyncio)
│   ├── uv.lock                      # Lock-файл uv
│   ├── requirements.txt             # Базовые зависимости
│   ├── requirements-lock.txt        # Полный freeze всех установленных пакетов (включая mlx/torch)
│   ├── app/
│   │   ├── __init__.py
│   │   ├── config.py                # pydantic-settings (.env, data_dir, модели, retention)
│   │   ├── db.py                    # SQLite (WAL, FK=ON) + FTS5 (unicode61) + safe MATCH escaping
│   │   ├── llm_client.py            # SmallAIClient (OpenAI-compatible, primary->fallback, Structured Outputs)
│   │   ├── exporter.py              # Экспорт в Obsidian-ready Markdown (.md)
│   │   ├── stt.py                   # DualChannelAudioProcessor + VAD + mlx-whisper + .m4a (afconvert/ffmpeg)
│   │   └── main.py                  # FastAPI + WebSocket (/ws/audio/{id}) + lifespan recovery
│   └── tests/                       # 152 автотеста (pytest)
│       ├── test_db.py
│       ├── test_llm_client.py
│       ├── test_exporter.py
│       ├── test_stt.py
│       └── test_api.py
└── macos-agent/                     # Нативный SwiftPM-агент (Swift 5 mode, macOS 14+)
    ├── Package.swift
    ├── .build/                      # Артефакты сборки SwiftPM
    └── Sources/CallScribe/
        ├── main.swift               # Точка входа (NSApplication, .accessory)
        ├── AppDelegate.swift        # Меню-бар (NSStatusItem), координация записи, HUD, бэкенда
        ├── Models.swift             # Codable-модели под точный контракт backend/app/main.py
        ├── BackendClient.swift      # REST + WebSocket-клиент + автозапуск uvicorn из backend/
        ├── AudioCaptureManager.swift# AVAudioEngine (mic) + ScreenCaptureKit (system) -> 16kHz PCM16
        ├── CallDetector.swift       # Мониторинг Zoom/Telegram/Teams/Slack + активности микрофона
        ├── HotkeyManager.swift      # Глобальный хоткей Option+Shift+R (Carbon)
        ├── FloatingHUDPanel.swift   # Полупрозрачный always-on-top NSPanel + SwiftUI
        └── HistoryWindow.swift      # Окно истории встреч, копирование .md и чат «Память созвонов»
```

---

## 3. Контракты и поток данных

### 3.1. Аудио и WebSocket (`macos-agent` → `backend`)
- Формат аудио: **16 kHz, mono, PCM16 (signed little-endian)**.
- WebSocket `/ws/audio/{meeting_id}` принимает:
  - **Бинарные фреймы:** `[1 байт канала][PCM16 bytes]`, где `0x01` = `mic` («Вы»), `0x02` = `system` («Собеседник»).
  - **JSON-фреймы (резервно):** `{"channel": "mic"|"system", "pcm16_b64": "..."}`.
- Сервер возвращает JSON-события:
  ```json
  {
    "type": "transcript",
    "segment_id": 42,
    "speaker": "Вы",
    "channel": "mic",
    "text": "...",
    "start_ms": 1200,
    "end_ms": 3400,
    "is_final": true
  }
  ```

### 3.2. REST API (`127.0.0.1:8765`)
- `GET /health` → статус бэкенда, вложенные объекты `stt` и `llm`.
- `POST /api/meetings/start` `{app_source, title?}` → `{meeting_id}`.
- `POST /api/meetings/{id}/stop` → финализация аудио (`.m4a` через `afconvert` / `ffmpeg`), очистка транскрипта и генерация саммари/задач через LLM (если настроен `SMALL_API_KEY`), экспорт `.md` в `CALLSCRIBE_DATA_DIR`. Повторный `/stop` защищён (`409 Conflict`).
- `POST /api/meetings/{id}/live-ask` `{mode: "missed"|"suggest"|"custom", prompt?}` → `{answer}`.
- `GET /api/meetings`, `GET /api/meetings/{id}`, `DELETE /api/meetings/{id}`.
- `POST /api/search-chat` `{query, meeting_id?}` → поиск по `segments_fts` + ответ `SmallAIClient.rag_answer` (или сырые сниппеты, если LLM отключён).

### 3.3. Small AI SDK (`backend/app/llm_client.py`)
- Базовый URL: `https://ai.skiftrade.kz/v1`, ключ: `SMALL_API_KEY` из `.env`.
- Основная модель: `vllm/deepseek-latest`, авто-фолбэк: `vllm/glm-latest` при `429`, `5xx`, таймаутах, сетевых ошибках и невалидном Structured Output.
- **Безопасность:** `SMALL_API_KEY` никогда не логируется и не попадает в `__repr__` / исключения. При отсутствии ключа бэкенд не падает — локальный STT и FTS5-поиск продолжают работать.

---

## 4. Критические нюансы и грабли (ОБЯЗАТЕЛЬНО К ПРОЧТЕНИЮ)

1. **На машине установлен только `CommandLineTools` (без полного `Xcode.app`)!**
   - Плагин макросов `SwiftUIMacros.StateMacro` отсутствует. **ЗАПРЕЩЕНО использовать `@State` в SwiftUI-вьюхах** — сборка упадёт с ошибкой `external macro implementation type 'SwiftUIMacros.StateMacro' could not be found`.
   - Используйте `@ObservedObject` / `@StateObject` + `@Published` в `ObservableObject` ViewModel (уже сделано в `FloatingHUDPanel.swift` и `HistoryWindow.swift`).
   - В `Package.swift` используется `swift-tools-version: 5.10` (Swift 5 language mode).

2. **Права доступа macOS (TCC) и `.app`-бандл:**
   - Прямой запуск `.build/release/CallScribe` без обёртки `.app` и `Info.plist` не имеет `NSMicrophoneUsageDescription` и `NSScreenCaptureUsageDescription`.
   - Всегда собирайте и запускайте через `./build_app.sh` → `dist/CallScribe.app` (внутри `Info.plist` с `LSUIElement = true` и ad-hoc `codesign`).

3. **Фокус и жизненный цикл окон в Swift:**
   - `FloatingHUDPanel` использует `[.borderless, .nonactivatingPanel]`, но переопределяет `canBecomeKey = true`, чтобы текстовое поле «Свой вопрос…» принимало ввод с клавиатуры.
   - `HistoryWindow` обязан иметь `window.isReleasedWhenClosed = false`, иначе повторное открытие после закрытия приведёт к крашу.

4. **Многопоточность и целостность в `backend/` (`main.py` и `stt.py`):**
   - `AudioSessionStorage.finalize()` выставляет `_finalized = True` **только после успешной конвертации** (чтобы при сбое можно было повторить).
   - `_process_chunk` отпускает `session.lock` перед `await _process_utterances(...)`, чтобы инференс `mlx-whisper` не блокировал второй аудиоканал.
   - `stop_meeting` выставляет `session.stopped = True` и закрывает активные WebSocket-соединения до `finalize()`.
   - На старте приложения (`lifespan`) все встречи, застрявшие в `status = 'processing'` после краша, переводятся в `'error'`.

5. **Python-окружение и `mlx-whisper`:**
   - В `backend/.venv` установлен `mlx-whisper==0.4.3` (и `torch`, `mlx-metal`). Если обновляете зависимости через `uv sync`, обязательно передавайте флаг `--extra mlx` (`uv sync --extra mlx`), иначе `uv` удалит `mlx-whisper`.

---

## 5. Команды для разработки и проверки

```bash
# 1. Тесты бэкенда (STT и LLM замоканы — работают мгновенно)
cd backend
uv run pytest -q

# 2. Сборка Swift-агента (debug)
cd macos-agent
swift build

# 3. Сборка release .app-бандла
./build_app.sh

# 4. Запуск приложения (предварительно скопировать .env.example -> .env и вписать SMALL_API_KEY)
open dist/CallScribe.app
```
