# CallScribe

**CallScribe** — нативный локальный (local-first) ИИ-диктофон и ассистент созвонов для **macOS (Apple Silicon)**.
Записывает звонки (Zoom, Google Meet, Telegram, Teams, Slack) **без подключения ботов** и виртуальных аудиодрайверов, транскрибирует речь локально на `mlx-whisper`, разделяет **«Вы» / «Собеседник»** и формирует структурированные заметки в Markdown.

---

## Возможности

- **Два режима работы:**
  - **Диктофон** — запись только с микрофона по одному клику.
  - **Созвон** — одновременный захват микрофона (`AVAudioEngine`) и системного звука (`ScreenCaptureKit`), без виртуальных аудиодрайверов.
- **Локальная транскрибация (`mlx-whisper`):**
  - `whisper-large-v3-turbo` на Apple Silicon с **Silero VAD**, `pre-speech` буфером (300 мс), шумоподавлением и AGC-нормализацией громкости.
  - Поддержка смешанной речи **`ru` / `kk` / `en`**, фильтр галлюцинаций и 2-проходная точная доработка после завершения записи.
  - Локальная диаризация собеседников и подавление акустического эха.
- **Нативный macOS Liquid Glass UI:**
  - Интерактивный **Menu Bar Popover** с выбором микрофона, индикатором разрешений и прогревом Whisper/RAM.
  - Перетаскиваемый **Dynamic Pill HUD** с двухканальной синусоидой, паузой/авто-паузой, живым черновиком текста и проактивным ИИ-суфлёром.
  - Единый **Workspace** (`NavigationSplitView`): аудиоплеер с перемоткой по клику на реплику, редактирование текста и спикеров, импорт `.mp3/.m4a/.wav/.mp4`, трекер Action Items, генератор Follow-up (Telegram/Slack/Email), гибридный поиск (SQLite FTS5 + векторные эмбеддинги), статистика и `.zip`-бэкапы.
  - Настройки приложения (`⌘,`) и автоэкспорт заметок в `~/Documents/CallScribe/*.md` (Obsidian-ready).

---

## Требования

- **macOS 14.0+** на **Apple Silicon** (M1/M2/M3/M4)
- **Python 3.11+** и [`uv`](https://docs.astral.sh/uv/)
- **Swift 5.10+** (достаточно `xcode-select --install`, полный Xcode не требуется)
- `ffmpeg` (`brew install ffmpeg`) — для импорта внешних медиафайлов и 2-го прохода по `.m4a`

---

## Быстрый старт

1. **Клонируйте репозиторий и настройте `.env`:**
   ```bash
   git clone git@github.com:safehome85/CallScribe.git
   cd CallScribe
   cp .env.example .env
   # Укажите SMALL_API_KEY в .env (опционально — без ключа локальный STT и поиск продолжают работать)
   ```

2. **Установите зависимости бэкенда:**
   ```bash
   cd backend
   uv sync --extra mlx
   cd ..
   ```

3. **Соберите `CallScribe.app`:**
   ```bash
   chmod +x build_app.sh
   ./build_app.sh
   ```

4. **Запустите приложение:**
   ```bash
   open dist/CallScribe.app
   ```
   *(Бандл можно перенести в `/Applications` — путь к `backend/` сохраняется автоматически в `Info.plist`.)*
   При первом запуске выдайте разрешения **Микрофон** и **Запись экрана и системного аудио** (`System Settings → Privacy & Security`).

---

## Архитектура

```text
CallScribe/
├── backend/                 # Python FastAPI + mlx-whisper + Silero VAD + SQLite FTS5
│   ├── app/
│   │   ├── main.py          # REST API + WebSocket /ws/audio/{id} + Pass 2 + Backup
│   │   ├── stt.py           # Silero VAD, Denoise, AGC, SpeakerDiarizer, mlx-whisper
│   │   ├── db.py            # SQLite (WAL, FTS5, embeddings, action_items, stats)
│   │   ├── llm_client.py    # OpenAI-compatible клиент с авто-фолбэком и Structured Outputs
│   │   ├── exporter.py      # Атомарный экспорт в Obsidian-ready Markdown
│   │   └── config.py        # Настройки из .env + безопасное маскирование ключей
│   └── tests/               # Автотесты pytest
├── macos-agent/             # Нативный SwiftPM-агент (macOS 14+)
│   ├── Package.swift
│   ├── Resources/AppIcon.icns
│   └── Sources/CallScribe/  # MenuBarPopover, Dynamic Pill HUD, Workspace, Settings, AudioCapture
├── docs/
│   └── implementation_plan.md
├── build_app.sh             # Сборка release-бинарника и упаковка CallScribe.app
└── .env.example             # Шаблон переменных окружения
```

---

## Тестирование

```bash
# Тесты Python-бэкенда
cd backend && uv run pytest -q

# Сборка Swift-агента
cd macos-agent && swift build
```

---

## Лицензия

[MIT](LICENSE)
