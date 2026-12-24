import json
import os
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, HttpUrl, PostgresDsn, RedisDsn, SecretStr, StringConstraints
from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Timeout = Annotated[float, Field(gt=0, allow_inf_nan=False)]
TopK = Annotated[int, Field(ge=1, le=30)]
ChunkCharLimit = Annotated[int, Field(ge=1, le=32000)]

SECRETS_DIR = Path("/run/secrets")
REQUIRED_SECRETS = ("database_url", "chat_api_keys", "session_secret")
OPTIONAL_SECRETS = ("redis_url", "embedding_api_key", "generation_api_key")
EPOCH_1_LORA = "Qwen3-4B-LoRA-epoch-1"
RETRIEVAL_LORA = "Qwen3-4B-LoRA-retrieval-v2"
QWEN_BASE = "Qwen/Qwen3-4B-Instruct-2507"


def _production_secrets() -> dict[str, object]:
    secrets: dict[str, object] = {}
    env_names = {name.lower() for name in os.environ}
    for name in REQUIRED_SECRETS + OPTIONAL_SECRETS:
        if name in env_names:
            raise ValueError(f"Remove {name.upper()} from the environment, use Docker secrets")
        path = SECRETS_DIR / name
        try:
            value = path.read_text(encoding="utf-8-sig").strip()
        except (OSError, UnicodeError):
            raise ValueError(f"Cannot read secret file {path}") from None
        if not value:
            if name in REQUIRED_SECRETS:
                raise ValueError(f"Empty secret file {path}")
            continue
        if name == "chat_api_keys":
            try:
                secrets[name] = json.loads(value)
            except ValueError:
                raise ValueError(f"Invalid JSON in {path}") from None
        else:
            secrets[name] = value
    return secrets


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", hide_input_in_errors=True)

    app_env: Literal["development", "production"] = "development"
    database_url: PostgresDsn = Field(repr=False)
    chat_api_keys: dict[NonEmpty, SecretStr]
    session_secret: SecretStr | None = Field(default=None, min_length=32, repr=False)
    redis_url: RedisDsn | None = Field(default=None, repr=False)
    redis_timeout: Timeout = 2
    chat_history_ttl: int = Field(default=604800, ge=60, le=31536000)
    chat_history_context_turns: int = Field(default=4, ge=1, le=10)

    embedding_base_url: HttpUrl = HttpUrl("http://127.0.0.1:8001")
    embedding_api_key: SecretStr | None = None
    embedding_model: NonEmpty = "qwen3-embedding-8b-q8_0"
    embedding_dimension: int = Field(default=4096, ge=4096, le=4096)
    embedding_query_instruction: str = "Given a question, retrieve knowledge-base passages that answer it"
    embedding_timeout: Timeout = 10

    generation_base_url: HttpUrl = HttpUrl("http://127.0.0.1:8002")
    generation_api_key: SecretStr | None = None
    generation_model: NonEmpty = EPOCH_1_LORA
    generation_enable_thinking: bool | None = None
    generation_timeout: Timeout = 30
    tokenize_timeout: Timeout = 3
    max_prompt_tokens: int = Field(default=4096, ge=256)
    max_answer_tokens: int = Field(default=512, gt=0)

    chat_scope_description: NonEmpty = (
        "Внутренняя база знаний компании в Confluence: рабочие процессы, регламенты, "
        "внутренние продукты, проекты и инструкции для сотрудников. Сюда входят "
        "эксплуатация и администрирование ИТ-инфраструктуры, настройка и диагностика "
        "рабочих систем, в том числе технологии и продукты сторонних поставщиков. "
        "Включены оборудование, виртуализация, кластеры, выделение и загрузка вычислительных "
        "ресурсов, образы ОС, сети, почта и рассылки, хранение и восстановление данных. "
        "Для этих тем подходят также любые вопросы об условиях, ограничениях, стоимости, "
        "показателях, заявках, согласованиях и ответственных."
    )
    top_k: TopK = 6
    search_mode: Literal["vector", "hybrid"] = "vector"
    hybrid_weight: float = Field(default=1.0, gt=0, le=2, allow_inf_nan=False)
    hybrid_context_order: Literal["rrf", "distance"] = "distance"
    max_cosine_distance: float | None = Field(default=None, ge=0, le=2)
    max_chunk_chars: ChunkCharLimit = 8000
    db_timeout: Timeout = 5
    request_timeout: Timeout = 45
    chat_user_rpm: int = Field(default=10, ge=1, le=10000)
    chat_ip_rpm: int = Field(default=30, ge=1, le=10000)
    chat_max_concurrent: int = Field(default=2, ge=1, le=128)
    chat_max_per_user: int = Field(default=1, ge=1, le=128)
    chat_queue_size: int = Field(default=3, ge=0, le=1000)
    chat_queue_timeout: Timeout = 15
    gpu_max_concurrent: int = Field(default=2, ge=1, le=128)
    embedding_max_concurrent: int = Field(default=1, ge=1, le=128)
    generation_max_concurrent: int = Field(default=2, ge=1, le=128)
    readiness_timeout: float = Field(default=2, gt=0, le=5)
    gpu_metrics_interval: Annotated[float, Field(ge=1, allow_inf_nan=False)] | None = None

    @property
    def scope_model(self) -> str:
        # При переключении основного адаптера сохраняем проверку темы и уточнений на базе.
        return QWEN_BASE if self.generation_model in (EPOCH_1_LORA, RETRIEVAL_LORA) else self.generation_model

    def __init__(self, **values: object) -> None:
        # Режим выбирается до чтения .env и одинаков для API и скриптов оценки.
        mode = os.environ.get("APP_ENV", "development")
        if mode not in ("development", "production"):
            raise ValueError("APP_ENV must be development or production")
        if mode == "production":
            values["_env_file"] = None
            values.update(_production_secrets())
        values["app_env"] = mode
        super().__init__(**values)

    @field_validator("database_url")
    @classmethod
    def validate_database_url(cls, value: PostgresDsn) -> PostgresDsn:
        if value.scheme not in {"postgres", "postgresql"} or not value.path or value.path == "/":
            raise ValueError("use a postgres:// or postgresql:// DSN with a database name")
        return value

    @field_validator("embedding_base_url", "generation_base_url")
    @classmethod
    def validate_model_url(cls, value: HttpUrl) -> HttpUrl:
        if value.username is not None or value.password is not None or value.query or value.fragment:
            raise ValueError("use a service base URL and configure the API key separately")
        return value

    @model_validator(mode="after")
    def validate_api_keys(self) -> "Settings":
        keys = [secret.get_secret_value() for secret in self.chat_api_keys.values()]
        if not keys or len(set(keys)) != len(keys):
            raise ValueError("configure a distinct API key for each principal")
        if any(len(key) < 24 or not key.isascii() or not key.isprintable() or " " in key for key in keys):
            raise ValueError("API keys must have at least 24 printable ASCII characters without spaces")
        if self.app_env == "production":
            database = self.database_url.hosts()[0]
            if database["username"] in (None, "", "postgres"):
                raise ValueError("Use a dedicated PostgreSQL application role")
            if database["password"] == "replace-with-local-password":
                raise ValueError("Replace the example database password")
            if any(key.startswith("replace-") for key in keys):
                raise ValueError("Replace the example chat API keys")
            if self.session_secret is None or self.session_secret.get_secret_value() in keys:
                raise ValueError("Use a separate session secret")
        return self
