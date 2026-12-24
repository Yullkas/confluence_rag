# Запуск моделей

Команды выполняются из корня проекта. Веса, адаптеры и исполняемые файлы загрузите отдельно. Выберите один вариант генерации. Для локального запуска без адаптеров подойдёт [базовая FP8 в WSL2](#эмбеддинги-на-cpu-и-базовая-fp8-на-gpu-в-wsl2). Для запуска FastAPI вернитесь к [инструкции](../README.md#запуск).

## Удалённая генерация

[compose.models.yml](../compose.models.yml) запускает два сервера vLLM на одном GPU с 24 ГБ. Нужен Docker Compose с поддержкой `gpus`. Веса загружаются из `~/models` или `QWEN_MODELS_DIR`. Сервер 4B ожидает три каталога адаптеров. Для первой эпохи задайте `QWEN_LORA_DIR` или положите адаптер в `~/confluence-lora-2507/run/epoch-1`.

Для сравнения предусмотрены третья эпоха в `~/confluence-lora-2507/run/epoch-3` (`QWEN_LORA_EPOCH3_DIR`) и [retrieval-v2](../experiments/lora/RETRIEVAL.md) в `~/confluence-lora-retrieval-2507-v2/run/epoch-1` (`QWEN_LORA_RETRIEVAL_DIR`). Все три каталога подключены только для чтения. В каждом должны быть `adapter_config.json` и `adapter_model.safetensors`. Для запуска без адаптеров исключите все монтирования в `/adapters/`, удалите блок от `--enable-lora` до последнего имени LoRA включительно и задайте `GENERATION_MODEL=Qwen/Qwen3-4B-Instruct-2507`.

Чтобы проверить службы, выполните на удалённом сервере следующие команды.

```bash
docker compose -f compose.models.yml ps
```

Если службы остановлены, запустите их из того же каталога.

```bash
docker compose -f compose.models.yml up -d --wait --wait-timeout 480
```

Если API работает на другом компьютере, настройте SSH-доступ к серверу моделей и проверьте ключ хоста. Замените пользователя и имя сервера в примере. Оставьте туннель открытым на время работы API.

```powershell
ssh -NT -o StrictHostKeyChecking=yes -o ExitOnForwardFailure=yes `
  -L 127.0.0.1:8002:127.0.0.1:8002 -L 127.0.0.1:8003:127.0.0.1:8003 `
  user@gpu.example.org
```

Порты vLLM доступны на loopback сервера и на loopback клиента через туннель. Если FastAPI работает на сервере с моделями, он подключается по тем же адресам напрямую.

| Веса | `GENERATION_BASE_URL` | `GENERATION_MODEL` |
|---|---|---|
| **Основной** · 4B FP8 + LoRA первой эпохи | `http://127.0.0.1:8002` | `Qwen3-4B-LoRA-epoch-1` |
| `Qwen3-4B-Instruct-2507-FP8` | `http://127.0.0.1:8002` | `Qwen/Qwen3-4B-Instruct-2507` |
| 4B FP8 + LoRA на 1 000 примерах | `http://127.0.0.1:8002` | `Qwen3-4B-LoRA-retrieval-v2` |
| `Qwen3-4B-Instruct-2507-FP8` + LoRA третьей эпохи | `http://127.0.0.1:8002` | `Qwen3-4B-LoRA-epoch-3` |
| `Qwen3-8B-FP8` | `http://127.0.0.1:8003` | `Qwen/Qwen3-8B-FP8` |

По умолчанию FastAPI использует `Qwen3-4B-LoRA-epoch-1` для ответа по фрагментам, включая повторную генерацию. При выборе `epoch-1` или `retrieval-v2` тему вопроса и переформулировку уточнений для поиска обрабатывает базовая `Qwen/Qwen3-4B-Instruct-2507` на том же сервере. Проверка готовности требует наличия базы и выбранного адаптера. Для остальных вариантов из таблицы выбранная модель выполняет обе задачи.

В существующем `.env` задайте `GENERATION_MODEL=Qwen3-4B-LoRA-epoch-1` и перезапустите FastAPI. Для возврата к предыдущему адаптеру укажите `GENERATION_MODEL=Qwen3-4B-LoRA-retrieval-v2` и снова перезапустите API. Если обе LoRA загружены на порту 8002, перезапуск vLLM и переиндексация Confluence не нужны. Для 8B используйте порт 8003. Режим thinking у 8B по умолчанию выключен. Обе службы используют контекстное окно в 5120 токенов. [Карточка Qwen3-8B-FP8](https://huggingface.co/Qwen/Qwen3-8B-FP8).

## Локальные модели на видеокарте с 12 ГБ

### Эмбеддинги на GPU в Windows

Распакуйте сборку llama.cpp b13638 Windows x64 CUDA 12.4 и соответствующий архив с CUDA DLL в `.local/llama-cpp/windows-cuda`. Сохраните `Qwen3-Embedding-8B-Q8_0.gguf` в `.local/models`. [Релиз llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b13638) · [Веса Qwen Q8_0](https://huggingface.co/Qwen/Qwen3-Embedding-8B-GGUF/blob/69d0e58/Qwen3-Embedding-8B-Q8_0.gguf).

В PowerShell запустите `.\scripts\serve-embeddings.ps1`. Сервер использует CUDA, `LAST` pooling и окно в 1024 токена. Он доступен на `127.0.0.1:8001` под именем `qwen3-embedding-8b-q8_0`. Для одновременной работы с генератором на видеокарте с 12 ГБ используйте описанный ниже запуск эмбеддингов на CPU.

### Локальная первая эпоха

На одной видеокарте с 12 ГБ запустите эмбеддинги на CPU в Windows и генерацию на GPU в WSL2. Для этого нужны веса исходной 4B в BF16 из [первого эксперимента](../experiments/lora/README.md) и обученный адаптер. Порты 8001 и 8002 должны быть свободны. В двух отдельных вкладках PowerShell из корня проекта выполните по одной команде.

```powershell
.\scripts\serve-embeddings.ps1 -Cpu
wsl.exe --exec env HF_HUB_OFFLINE=1 bash scripts/serve-local-model.sh generation-epoch-1
```

Скрипт читает базу из `.local/models/Qwen3-4B-Instruct-2507` и адаптер из `.local/lora/server/run/epoch-1`. При необходимости задайте пути WSL через `GENERATION_MODEL_PATH` и `QWEN_LORA_DIR`. Бюджет GPU по умолчанию равен 0,81. После загрузки на порту 8002 доступны базовая 4B и `Qwen3-4B-LoRA-epoch-1`. Запустите [FastAPI](../README.md#запуск) и проверьте `/health/ready`. Для возврата к удалённой генерации сначала остановите локальный vLLM, чтобы освободить порт туннеля. В этом режиме локального запуска резервные адаптеры и 8B не загружаются.

### Эмбеддинги на CPU и базовая FP8 на GPU в WSL2

Скрипт запускает `Qwen3-Embedding-8B Q8_0` на CPU через `llama-server` и `Qwen3-4B-Instruct-2507-FP8` на GPU через vLLM. Обе службы доступны по HTTP на `127.0.0.1`. Выполните команды в WSL2 из каталога проекта. [Сборки llama.cpp](https://github.com/ggml-org/llama.cpp/releases) · [Установка vLLM](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/).

1. Подготовьте CPU-сборку `llama-server` и GGUF-файл, с которым проверена совместимость текущего индекса. В локальной установке файл находится в `~/qwen-embedding/models/Qwen3-Embedding-8B-Q8_0.gguf`. Для другого расположения задайте `EMBEDDING_GGUF`. Скрипт ищет `llama-server` в `PATH` и `.local/llama-cpp`. Путь можно указать через `LLAMA_SERVER`.
2. Скачайте генератор в каталог проекта. В примере `hf` находится в виртуальном окружении vLLM. При необходимости укажите `VLLM_BIN` вместо `~/qwen-embedding/.venv/bin/vllm` и `GENERATION_MODEL_PATH` вместо каталога `.local/models/Qwen3-4B-Instruct-2507-FP8`.

   ```bash
   "$HOME/qwen-embedding/.venv/bin/hf" download Qwen/Qwen3-4B-Instruct-2507-FP8 \
     --local-dir .local/models/Qwen3-4B-Instruct-2507-FP8
   ```

3. Освободите порт `8001`, если там запущен прежний сервер эмбеддингов. Запустите команды в двух терминалах WSL.

   ```bash
   bash scripts/serve-local-model.sh embeddings
   bash scripts/serve-local-model.sh generation
   ```

4. Проверьте `/v1/models` на портах `8001` и `8002`, затем запустите FastAPI и отправьте контрольный вопрос через `POST /api/v1/chat`.

CPU-сервер использует `LAST` pooling, 4096 измерений и окно в 1024 токена. По умолчанию он запускается на шести потоках. Число можно задать через `EMBEDDING_CPU_THREADS`. Генератор использует окно в 5120 токенов, до двух параллельных последовательностей и `--gpu-memory-utilization 0.65`. Бюджет GPU можно задать через `GENERATION_GPU_UTILIZATION`. Режим `generation` запускает только базовую модель. Для него укажите в `.env` значение `GENERATION_MODEL=Qwen/Qwen3-4B-Instruct-2507`.

Под WSL2 скрипт задаёт `VLLM_USE_V2_MODEL_RUNNER=0` для совместимости с установленным vLLM 0.27.1. Это устраняет ошибку `UVA is not available` при запуске. [Отчёт об ошибке vLLM](https://github.com/vllm-project/vllm/issues/50239).

Qwen рекомендует добавлять инструкцию к поисковому запросу и векторизовать документы без неё. Сверьте на нескольких исходных чанках совместимость старых векторов с подключённой службой, включая ревизию, токенизацию, обрезку текста и pooling. После проверки сравните порядок результатов на известных вопросах. [Карточка Qwen3-Embedding-8B](https://huggingface.co/Qwen/Qwen3-Embedding-8B).
