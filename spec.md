# CallScribe — Спецификация ИИ-диктофона для macOS

## 1. Обзор и цель
**CallScribe** — локальный (local-first) ИИ-диктофон для macOS (Apple Silicon), который незаметно записывает созвоны (Zoom, Google Meet, Telegram, Teams, Slack и др.) без подключения ботов, в реальном времени транскрибирует речь с разделением **«Вы»** / **«Собеседники»**, даёт ИИ-подсказки прямо во время звонка и формирует структурированные заметки, задачи и базу знаний по всем прошлым встречам.

### Ключевые принципы
- **Zero-bot & Privacy-first:** захват звука на уровне macOS (`ScreenCaptureKit` + `AVAudioEngine`), распознавание речи (`mlx-whisper`) полностью локально на Apple Silicon.
- **Бесплатный ИИ-анализ:** весь LLM-анализ (очистка терминов, живые подсказки, саммари, Action Items, чат с памятью) работает через **Small AI SDK** (`https://ai.skiftrade.kz/v1`, модели `vllm/deepseek-latest` и `vllm/glm-latest` с авто-фолбэком).
- **Языки и домен:** русский, казахский (`ru↔kk`) и английский IT/бизнес-жаргон.

---

## 2. Стек технологий

| Компонент | Технология | Назначение |
|---|---|---|
| **macOS Agent (UI + Audio)** | Swift 6 (`SwiftPM`, `AppKit`/`SwiftUI`, `ScreenCaptureKit`, `AVAudioEngine`) | Меню-бар, авто-детект созвонов, глобальный хоткей, захват 2 аудио-каналов (Mic + System Audio), компактный полупрозрачный HUD поверх окон |
| **Local Backend** | Python 3.11+, `FastAPI`, `uvicorn`, `websockets` | Приём аудио-потока, управление сессиями, оркестрация STT/LLM, REST & WebSocket API |
| **STT (Распознавание речи)** | `mlx-whisper` (`whisper-large-v3-turbo` / `large-v3`) + `silero-vad` | Потоковая транскрибация в реальном времени на Apple Silicon GPU/ANE с `initial_prompt` под IT-термины |
| **LLM (ИИ-анализ)** | Small AI SDK (`openai` Python client → `https://ai.skiftrade.kz/v1`) | Живые подсказки, очистка транскрипта, саммари, задачи, RAG-чат по прошлым созвонам |
| **Хранилище и поиск** | `SQLite` + `FTS5` + локальные `.m4a` и `.md` | Хранение встреч, сегментов, заметок, полнотекстовый поиск, автоэкспорт в Markdown (Obsidian/Git) |

---

## 3. Пользовательский сценарий (UX Flow)

1. **Ожидание и авто-детект:**
   - Приложение работает в меню-баре macOS.
   - Отслеживает активацию микрофона / запуск видеозвонков (Zoom, Google Meet в браузере, Telegram, Teams, Slack).
   - Показывает ненавязчивое уведомление / мини-пилюлю: **«Обнаружен созвон — Записать?»** (1 клик для старта). Также старт/стоп доступен по глобальному хоткею (например, `⌥⇧R`) или из меню-бара.
2. **Во время звонка (Live HUD):**
   - Открывается компактное полупрозрачное окно поверх окон (можно свернуть/перетащить).
   - В реальном времени бежит лента реплик с метками **`Вы`** (канал микрофона) и **`Собеседник`** (канал системного звука).
   - Кнопки быстрых ИИ-действий в HUD:
     - **«Что я пропустил?»** (выжимка за последние 3–5 минут)
     - **«Подскажи ответ»** (генерация тезисов ответа на последний вопрос собеседника)
     - **Произвольный вопрос** по текущему разговору.
3. **После звонка (Post-call & Export):**
   - Остановка записи → сохранение сжатого аудио `.m4a` (с настраиваемым сроком автоочистки, например 7/30 дней или «хранить»).
   - Опциональная постобработка: очистка IT-жаргона и `ru/kz` переключений через LLM, опциональная диаризация нескольких собеседников на системном канале.
   - Генерация итоговой карточки: **Краткое саммари**, **Ключевые решения**, **Action Items (задачи)**.
   - Автоматический экспорт в **Markdown-файл** (`~/Documents/CallScribe/YYYY-MM-DD_title.md` или указанная папка Obsidian) + кнопка **«Копировать»** в 1 клик.
4. **Память по прошлым созвонам:**
   - Полнотекстовый поиск (`SQLite FTS5`) по всем прошлым транскрибациям и саммари.
   - Чат с базой знаний: пользователь задаёт вопрос («О чём мы договаривались с командой по API на прошлой неделе?»), система находит релевантные фрагменты через FTS5 и синтезирует ответ через Small AI SDK со ссылками на конкретные встречи.

---

## 4. Схема данных (SQLite)

```sql
CREATE TABLE meetings (
    id TEXT PRIMARY KEY,              -- UUID
    title TEXT NOT NULL,              -- Авто-заголовок от LLM или ручной
    started_at TEXT NOT NULL,         -- ISO-8601
    ended_at TEXT,
    duration_sec INTEGER DEFAULT 0,
    app_source TEXT,                  -- zoom / meet / telegram / manual
    audio_path TEXT,                  -- путь к .m4a (nullable после очистки)
    markdown_path TEXT,               -- путь к экспортированному .md
    status TEXT NOT NULL              -- recording | processing | ready | error
);

CREATE TABLE segments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    speaker TEXT NOT NULL,            -- 'Вы' | 'Собеседник' | 'Спикер 1' ...
    channel TEXT NOT NULL,            -- 'mic' | 'system'
    start_ms INTEGER NOT NULL,
    end_ms INTEGER NOT NULL,
    raw_text TEXT NOT NULL,
    clean_text TEXT,                  -- после постобработки LLM
    language TEXT                     -- ru | kk | en | mixed
);

CREATE TABLE ai_notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    summary TEXT,
    decisions_json TEXT,              -- JSON-массив решений
    action_items_json TEXT,           -- JSON-массив {owner, task, deadline}
    model_used TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE chat_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    meeting_id TEXT REFERENCES meetings(id) ON DELETE CASCADE, -- NULL = глобальный чат
    role TEXT NOT NULL,               -- 'user' | 'assistant'
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);

-- Полнотекстовый поиск
CREATE VIRTUAL TABLE segments_fts USING fts5(
    meeting_id UNINDEXED,
    speaker,
    content,
    tokenize = 'unicode61'
);
```

---

## 5. Внешние и внутренние API

### 5.1. Локальный API Python-бэкенда (`127.0.0.1:8765`)
- `GET /health` — статус бэкенда, загруженность модели `mlx-whisper`, доступность Small AI SDK.
- `POST /api/meetings/start` — создать сессию записи (`{app_source, title?}`) → `{meeting_id}`.
- `WS /ws/audio/{meeting_id}` — бинарный/JSON стрим аудио-чанков (16kHz mono PCM16 с тегом канала `mic` / `system`). Возвращает JSON-события `{"type": "transcript", "speaker": "Вы", "text": "...", "is_final": true}`.
- `POST /api/meetings/{id}/stop` — завершить запись, сохранить `.m4a`, запустить пост-обработку и экспорт `.md`.
- `POST /api/meetings/{id}/live-ask` — быстрый вопрос во время звонка (`{mode: "missed" | "suggest" | "custom", prompt?}`) → ответ с учётом последних N минут транскрипта.
- `GET /api/meetings` / `GET /api/meetings/{id}` — список и детали встреч.
- `POST /api/search-chat` — вопрос по памяти прошлых созвонов (`{query, meeting_id?}`).

### 5.2. Small AI SDK (`https://ai.skiftrade.kz/v1`)
- Авторизация через `SMALL_API_KEY` (из `.env`, без хардкода).
- Основная модель: `vllm/deepseek-latest` (быстрая и точная для структурированных выводов, саммари, IT-терминов).
- Фолбэк / `ru↔kk`: `vllm/glm-latest` (при 429/5xx или для казахского контекста).
- Все ответы LLM для саммари/задач валидируются через **Pydantic (Structured Outputs)**.

---

## 6. Надёжность, права доступа и безопасность
- **Права macOS:** при первом запуске приложение проверяет и запрашивает разрешения `Screen & System Audio Recording` и `Microphone`, показывая понятную подсказку при отказе.
- **Локальный биндинг:** бэкенд слушает строго `127.0.0.1` (без доступа из внешней сети).
- **Секреты:** `SMALL_API_KEY` и настройки хранятся в `.env` / macOS Keychain, не попадают в логи и Git.
- **Буферизация:** при кратковременном рестарте бэкенда Swift-агент буферизует чанки в памяти/временном файле, чтобы не потерять аудио.
