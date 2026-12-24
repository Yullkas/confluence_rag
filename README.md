# Чат по базе знаний Confluence

Веб-чат и API на FastAPI отвечают по фрагментам статей из PostgreSQL с pgvector и возвращают ссылки на источники. Для запуска нужны **готовый индекс и два сервиса моделей**. Веса и материалы Confluence в репозиторий не входят. Redis нужен только для истории диалогов.

## Первая настройка

Команды для PowerShell выполняйте из корня проекта с Python 3.10+.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Заполните `.env` по [шаблону](.env.example).

- `DATABASE_URL` — подключение к PostgreSQL с правами чтения `articles` и `chunks`. Для новой БД примените [миграцию](migrations/001_articles_and_chunks.sql) от имени владельца и загрузите статьи с векторами `vector(4096)` внешним процессом. Миграция создаёт пустые таблицы.
- `CHAT_API_KEYS` — JSON с именами пользователей и уникальными случайными ключами от 24 печатных ASCII-символов без пробелов. Замените пример. Все ключи открывают один и тот же индекс.
- `EMBEDDING_BASE_URL` и `GENERATION_BASE_URL` — адреса сервисов без `/v1`. Сверьте `EMBEDDING_MODEL` с моделью индекса. Для сервера без LoRA задайте `GENERATION_MODEL=Qwen/Qwen3-4B-Instruct-2507`.
- `REDIS_URL` — адрес Redis для сохранения диалогов. Для отдельных вопросов оставьте строку закомментированной.

## Запуск

1. Запустите PostgreSQL и, если включена история, [Redis](docs/api.md#redis). На Windows проверьте состояние PostgreSQL командой `Get-Service -Name 'postgres*'`. Для Redis в WSL2 команда `wsl.exe -- redis-cli ping` должна вернуть `PONG`.
2. Запустите [модели](docs/models.md) в отдельных терминалах или подключите готовые сервисы. Для локального варианта с подготовленными весами, Windows и WSL2 выполните по одной команде в каждой вкладке.

   ```powershell
   .\scripts\serve-embeddings.ps1 -Cpu
   wsl.exe --exec env HF_HUB_OFFLINE=1 bash scripts/serve-local-model.sh generation-epoch-1
   ```

3. В новой вкладке запустите API.

   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log --no-proxy-headers
   ```

## Проверки состояния

Для локальных сервисов без авторизации моделей выполните в отдельной вкладке.

```powershell
(Invoke-RestMethod http://127.0.0.1:8001/v1/models).data.id
(Invoke-RestMethod http://127.0.0.1:8002/v1/models).data.id
Invoke-RestMethod http://127.0.0.1:8000/health/live
Invoke-RestMethod http://127.0.0.1:8000/health/ready | ConvertTo-Json
```

| Проверка | Ожидаемый результат с настройками шаблона |
| --- | --- |
| `8001` | `qwen3-embedding-8b-q8_0` |
| `8002` | `Qwen/Qwen3-4B-Instruct-2507` и `Qwen3-4B-LoRA-epoch-1` |
| `/health/live` | `200` и `status=ok` |
| `/health/ready` | `200` и `status=ready`. В `checks` у `postgres`, `embedding`, `generation` и подключённого `redis` стоит `ok`. |

При `503` ищите `unavailable` в `checks`, при `504` — `timeout`. Проверка готовности не запускает генерацию и проходит даже на пустых таблицах.

**Проверка ответа.** Откройте [веб-чат](http://127.0.0.1:8000/), введите ключ из `CHAT_API_KEYS` в меню «Доступ к API» и задайте вопрос с известным ответом. Сверьте текст и ссылку с исходной статьёй. При включённой истории задайте уточнение и обновите страницу. Для проверки через HTTP используйте [Swagger UI](http://127.0.0.1:8000/docs) или [пример для PowerShell](docs/api.md#http-api).

Для остановки локальных процессов нажмите `Ctrl+C` в каждой вкладке, начиная с API.

## Проверки

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

Модели в тестах заменены имитациями. Для интеграционных тестов перед запуском задайте в окружении `TEST_DATABASE_URL` и `TEST_REDIS_URL` для отдельных тестовых PostgreSQL с pgvector и Redis. Без них соответствующие тесты пропускаются.

## Документация

| Документ | Что в нём |
| --- | --- |
| [Архитектура](ARCHITECTURE.md) | Схемы взаимодействия, поиск, параметры и проверка цитат |
| [Запуск моделей](docs/models.md) | Веса, llama.cpp, vLLM, WSL2 и SSH-туннель |
| [Развёртывание](DEPLOYMENT.md) | Docker Compose, Nginx, HTTPS и секреты |
| [API и история](docs/api.md) | Примеры запросов и ответов, Redis, лимиты и логи |
| [Нагрузочные тесты](LOAD_TEST.md) | Сценарии, задержки и выбор размера очереди |
| [Оценка RAG](docs/evaluation.md) | Формат выборки, сравнение генераторов и [результаты ROUGE](docs/rouge-comparison.md) |
| [Дообучение LoRA](docs/lora-training.md) | Подготовка данных, [эксперименты](experiments/lora/README.md) и [итоги сравнения](experiments/lora/FINAL72.md) |
| [Данные](DEFENSE_DATA.md) | Подготовка и обезличивание корпуса, разбиение статей на фрагменты |
