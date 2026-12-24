# Развёртывание FastAPI

Образ содержит API и веб-чат. В разработке API доступен на `127.0.0.1:8000` хоста. В production только Nginx публикует порты 80 и 443. Все команды выполняются из корня проекта.

## Учебный запуск и разработка

Для демонстрации на одном компьютере используйте `http://127.0.0.1:8000/`. Раздел про production ниже опционален. Домен, выделенный IP и сертификат для локального запуска не нужны. Лимиты и очередь включены и при прямом запуске из Python, и в `compose.dev.yml`. Используйте один процесс API. При прямых подключениях без прокси запускайте Uvicorn с `--no-proxy-headers`, чтобы клиентский заголовок не влиял на лимит IP.

Для запуска без Docker по-прежнему подходит локальный `.env` из [README](README.md#первая-настройка). Для контейнера подготовьте отдельный файл, чтобы сохранить адреса локального запуска.

```powershell
Copy-Item .env.example .env.docker
```

Задайте в `.env.docker` тестовые реквизиты БД и ключи чата. Исправьте адреса БД, Redis и моделей. Для служб хоста можно использовать `host.docker.internal`, если они принимают подключения с адреса Docker. Внутри контейнера `127.0.0.1` указывает на сам контейнер. Сервер или SSH-туннель, слушающий только loopback хоста, в обычной мостовой сети Linux через шлюз недоступен. Используйте закрытую сеть с доступом только от API. Не открывайте порты БД и моделей в интернет.

```powershell
docker compose --env-file .env.docker -f compose.dev.yml up --build --wait
Invoke-RestMethod http://127.0.0.1:8000/health/live
```

Compose монтирует `app/` и `.env.docker` для чтения. Процессу с UID 10001 нужен доступ к обоим путям. Uvicorn следит за изменениями Python-файлов. После правок настроек пересоздайте контейнер с `up --force-recreate --wait`. Для остановки используйте `docker compose --env-file .env.docker -f compose.dev.yml down`.

## Production на Linux

Создайте файл несекретных параметров, если его ещё нет. При обновлении существующей установки перенесите в него новые переменные из [.env.production.example](.env.production.example).

```bash
cp -n .env.production.example .env.production
```

### Сеть

```text
Корпоративная сеть → HTTPS 443 → Nginx → proxy → api:8000
                                                 ├─ dependencies → PostgreSQL, Redis, модели
                                                 └─ models → локальный vLLM (опционально)
```

- `RAG_HOST` — DNS-имя в нижнем регистре без схемы, порта и пути. Оно должно совпадать с именем в сертификате. Пример в командах — `chat.example.org`.
- `RAG_BIND_IP` — IPv4-адрес интерфейса хоста. По умолчанию `127.0.0.1` доступен только на сервере. Для сотрудников задайте частный адрес, направьте на него корпоративную DNS-запись и разрешите вход только из нужных сетей. Освободите порты 80 и 443 на этом адресе.
- `RAG_PROXY_PREFIX` задаёт первые три октета свободной подсети /24. По умолчанию это `172.30.77.0/24`. Проверьте отсутствие пересечений с VPN, сетями хоста и Docker. Внутреннюю сеть `proxy` разделяют API и Nginx. Uvicorn доверяет заголовкам прокси только с адреса `.2` этой сети. Nginx перезаписывает клиентские заголовки адреса и схемы.
- К сети `edge` подключён только Nginx. Через отдельную сеть `dependencies` API выходит к внешним службам. Настройте правила исходящего доступа к разрешённым адресам на инфраструктуре хоста. Сами сети Compose не ограничивают назначения исходящих соединений. Не публикуйте порты БД и моделей для пользователей.
- Укажите адреса эмбеддингов и генерации, достижимые из контейнера. Для соединений между хостами используйте защищённую сеть или TLS. Сверьте модель эмбеддингов с индексом.

Если [compose.models.yml](compose.models.yml) работает на том же Docker Engine с исходным именем проекта, добавьте `-f compose.local-models.yml` после `-f compose.prod.yml` во всех командах ниже. API подключится к существующей сети `confluence-rag-models_default`. Задайте `GENERATION_BASE_URL=http://qwen-4b:8000` или `http://qwen-8b:8000` и соответствующий `GENERATION_MODEL`. Эмбеддинги подключаются отдельно. Сетевой режим этого дополнения не подходит для удалённого GPU-сервера.

### Основная модель чата

В существующем `.env.production` укажите `GENERATION_MODEL=Qwen3-4B-LoRA-epoch-1` и адрес сервера 4B. Для общей сети Compose это `GENERATION_BASE_URL=http://qwen-4b:8000`. Убедитесь, что в `/v1/models` зарегистрированы этот адаптер и `Qwen/Qwen3-4B-Instruct-2507` для темы и уточнений. Каталог адаптера задаётся через `QWEN_LORA_DIR` в [конфигурации моделей](compose.models.yml).

После изменения переменных пересоздайте контейнер API и проверьте `/health/ready`. Для возврата к предыдущему адаптеру задайте `GENERATION_MODEL=Qwen3-4B-LoRA-retrieval-v2` и пересоздайте API. Если обе LoRA уже загружены, сервер моделей можно оставить запущенным. Индекс Confluence остаётся прежним.

### Сертификат HTTPS

Получите сертификат с SAN для `RAG_HOST` у доверенного удостоверяющего центра. Сохраните полную цепочку и соответствующий закрытый ключ PEM без интерактивного запроса пароля в `RAG_TLS_DIR`. Ключ получает только контейнер Nginx. Для стандартного Docker на Linux выделите отдельный GID 10002 и скопируйте файлы из защищённого каталога. Подставьте свои пути к исходным файлам.

```bash
sudo install -d -m 0700 /etc/confluence-rag/tls
sudo install -o root -g 10002 -m 0440 /secure/fullchain.pem /etc/confluence-rag/tls/fullchain.pem
sudo install -o root -g 10002 -m 0440 /secure/privkey.pem /etc/confluence-rag/tls/privkey.pem
sudo openssl x509 -in /etc/confluence-rag/tls/fullchain.pem -noout -dates -checkhost chat.example.org
```

[Конфигурация Nginx](deploy/nginx/nginx.conf.template) разрешает TLS 1.2 и 1.3, включает HSTS на год и ограничивает тело запроса 32 КиБ. Порт 80 перенаправляет только GET и HEAD на фиксированный HTTPS-хост. Отправляйте ключи и запросы чата сразу по HTTPS. Через прокси доступны веб-чат, статика, `/api/v1/` и проверки состояния. Интерфейс документации и OpenAPI закрыты. Если повышаете `REQUEST_TIMEOUT` до 60 секунд или больше, увеличьте `proxy_read_timeout` и `stop_grace_period` с запасом.

Выпуск и продление выполняет ваша инфраструктура. Настройте контроль срока действия. Для ротации сохраните предыдущую пару файлов в защищённом месте, повторите команды `install` и пересоздайте Nginx, чтобы перемонтировать файлы. Проверьте конфигурацию и доступ по HTTPS. При ошибке верните предыдущую пару и повторите пересоздание.

```bash
sudo docker compose --env-file .env.production -f compose.prod.yml up -d --no-deps --force-recreate --wait nginx
sudo docker compose --env-file .env.production -f compose.prod.yml exec nginx nginx -t -c /tmp/nginx.conf
curl -fsS https://chat.example.org/health/live
```

### Файлы секретов

Подготовьте `RAG_SECRETS_DIR` вне проекта. Для каждого из шести имён нужен отдельный обычный файл в UTF-8. Записывайте только значение без префикса `ИМЯ=` и внешних кавычек. Пустой файл явно отключает соответствующую необязательную настройку. Отсутствующий либо недоступный для чтения файл останавливает запуск. Передача этих секретов через окружение запрещена в production.

| Имя файла | Содержимое |
|---|---|
| `database_url` | Обязательный PostgreSQL DSN для отдельной роли чтения, например `postgresql://rag_reader:password@db.internal:5432/knowledge`. Пользователь `postgres` запрещён. |
| `chat_api_keys` | Обязательный JSON-объект вида `{"reader":"<индивидуальный случайный ключ>"}`. Нужны уникальные ключи длиной от 24 печатных ASCII-символов без пробелов. |
| `session_secret` | Независимый случайный секрет для подписи cookie, минимум 32 символа. |
| `redis_url` | Строка подключения к Redis с учётными данными. Оставьте пустым для работы без истории. |
| `embedding_api_key` | Ключ сервиса эмбеддингов или пустой файл. |
| `generation_api_key` | Ключ генератора или пустой файл. |

[Docker Compose Secrets](https://docs.docker.com/compose/how-tos/use-secrets/) монтирует файлы в `/run/secrets` только для API. Защиту исходных файлов и резервных копий обеспечивает хост. В обычном Docker на Linux без переназначения UID/GID процесс контейнера работает как `10001:10001`. Выделите для него отдельную группу с GID 10001. При использовании rootless Docker согласуйте права с отображением идентификаторов на хосте.

Пример первичной подготовки для стандартного Docker с каталогом по умолчанию. Выполните один раз на сервере. Скрипт создаёт новый каталог, отказывается заменять существующий, генерирует первый ключ и секрет подписи без вывода значений на экран.

```bash
sudo python3 - <<'PY'
import json
import os
import secrets
from pathlib import Path

folder = Path("/etc/confluence-rag/secrets")
folder.mkdir(mode=0o700, parents=True, exist_ok=False)
for name, value in {
    "chat_api_keys": json.dumps({"reader": secrets.token_urlsafe(32)}),
    "session_secret": secrets.token_urlsafe(48),
    "database_url": "",
    "redis_url": "",
    "embedding_api_key": "",
    "generation_api_key": "",
}.items():
    path = folder / name
    path.write_text(value, encoding="utf-8")
    os.chown(path, 0, 10001)
    path.chmod(0o440)
PY
sudoedit /etc/confluence-rag/secrets/database_url
```

Заполните остальные файлы при необходимости. Передавайте ключи пользователям через защищённый канал. Каждому владельцу нужна отдельная запись в `chat_api_keys`, иначе история станет общей. Все владельцы по-прежнему имеют доступ ко всему индексу.

### Первый запуск и проверка

```bash
sudo docker compose --env-file .env.production -f compose.prod.yml config --quiet
sudo docker compose --env-file .env.production -f compose.prod.yml run --rm --no-deps nginx nginx -t -c /tmp/nginx.conf
sudo docker compose --env-file .env.production -f compose.prod.yml up -d --build --wait --wait-timeout 120
curl -fsS https://chat.example.org/health/live
curl -i https://chat.example.org/health/ready
```

Замените имя в командах значением `RAG_HOST`. До настройки DNS можно добавить `--resolve chat.example.org:443:127.0.0.1` с фактическим адресом привязки. Для внутреннего УЦ при необходимости укажите `--cacert /path/to/ca.pem`.

Ожидаются `{"status":"ok"}` и `200` со статусом `ready`. В production Compose проверяет готовность API каждые 15 секунд и ждёт здорового состояния при `up --wait`. Статус `unhealthy` сам по себе не останавливает маршрутизацию Nginx. При ошибке посмотрите [результаты проверок](README.md#проверки-состояния) и `docker compose --env-file .env.production -f compose.prod.yml ps`. Затем проверьте через HTTPS вход, ответ со ссылкой на известную статью и продолжение диалога при включённом Redis.

После ротации проверьте владельца и права файлов, затем пересоздайте контейнер. Приложение загружает секреты при старте. Замена `session_secret` завершает все веб-сессии. Замена API-ключа отзывает сессии соответствующего владельца.

```bash
sudo docker compose --env-file .env.production -f compose.prod.yml up -d --force-recreate --wait --wait-timeout 120
```

Для остановки используйте `sudo docker compose --env-file .env.production -f compose.prod.yml down`. Начальные лимиты составляют 2 CPU и 1 ГиБ памяти. Уточните их после нагрузочных тестов. Образ использует Python 3.12 и [requirements.lock](requirements.lock). При изменении зависимостей обновите lock-файл командой из его заголовка и повторите тесты.
