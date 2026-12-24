import json

import pytest
from fastapi.testclient import TestClient

from app import config
from app.api.auth import SESSION_COOKIE
from app.config import Settings
from app.main import create_app

TEST_KEY = "test-only-client-key-for-production"
TEST_SECRET = "test-only-signing-secret-for-production"


@pytest.fixture
def production(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for field in Settings.model_fields:
        monkeypatch.delenv(field.upper(), raising=False)
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setattr(config, "SECRETS_DIR", tmp_path)
    (tmp_path / ".env").write_text("TOP_K=29\nCHAT_API_KEYS=invalid-json\n", encoding="utf-8")
    for name, value in {
        "database_url": "postgresql://rag_reader:private-password@db/knowledge",
        "chat_api_keys": json.dumps({"reader": TEST_KEY}),
        "session_secret": TEST_SECRET,
        "redis_url": "",
        "embedding_api_key": "",
        "generation_api_key": "",
    }.items():
        (tmp_path / name).write_text(value + "\n", encoding="utf-8")
    return tmp_path


def test_production_ignores_dotenv_and_reads_files(production, monkeypatch):
    assert Settings().top_k == 6
    monkeypatch.setenv("TOP_K", "9")
    settings = Settings()
    assert settings.top_k == 9
    assert settings.app_env == "production"
    assert settings.redis_url is settings.embedding_api_key is settings.generation_api_key is None
    assert settings.chat_api_keys["reader"].get_secret_value() == TEST_KEY
    assert settings.session_secret.get_secret_value() == TEST_SECRET
    for sensitive in (TEST_KEY, TEST_SECRET, "private-password"):
        assert sensitive not in repr(settings)

    (production / "redis_url").write_text("redis://redis:6379/0", encoding="utf-8")
    (production / "generation_api_key").write_text("generator-token\n", encoding="utf-8")
    (production / "embedding_api_key").write_text("embedding-token\n", encoding="utf-8")
    settings = Settings()
    assert settings.redis_url.host == "redis"
    assert settings.generation_api_key.get_secret_value() == "generator-token"
    assert settings.embedding_api_key.get_secret_value() == "embedding-token"


@pytest.mark.parametrize("name", config.REQUIRED_SECRETS + config.OPTIONAL_SECRETS)
def test_production_rejects_env_secrets(production, monkeypatch, name):
    monkeypatch.setenv(name.upper(), "must-not-be-logged")
    with pytest.raises(ValueError, match=name.upper()) as error:
        Settings()
    assert "must-not-be-logged" not in str(error.value)


@pytest.mark.parametrize("name", config.REQUIRED_SECRETS)
def test_production_requires_readable_nonempty_secrets(production, name):
    path = production / name
    path.write_text(" \n", encoding="utf-8")
    with pytest.raises(ValueError, match=name):
        Settings()
    path.unlink()
    with pytest.raises(ValueError, match=name):
        Settings()


@pytest.mark.parametrize(("name", "value"), [
    ("session_secret", "short-secret"),
    ("session_secret", TEST_KEY),
    ("database_url", "postgresql://postgres:example@localhost/db"),
    ("database_url", "postgresql://rag_reader:replace-with-local-password@localhost/db"),
    ("chat_api_keys", '{"reader": "invalid-json"'),
    ("chat_api_keys", '{"reader": "replace-this-demo-key-before-production"}'),
])
def test_production_invalid_secrets_are_redacted(production, name, value):
    (production / name).write_text(value, encoding="utf-8")
    with pytest.raises(ValueError) as error:
        Settings()
    assert value not in str(error.value)


@pytest.mark.parametrize("rotated", ["session_secret", "chat_api_keys"])
def test_production_cookie_and_rotation(production, rotated):
    with TestClient(create_app(), base_url="https://testserver") as client:
        assert client.get("/health/live").json() == {"status": "ok"}
        login = client.post("/api/v1/chat/session", headers={"Authorization": f"Bearer {TEST_KEY}"})
        assert login.status_code == 204
        assert "Secure" in login.headers["set-cookie"]
        assert client.get("/api/v1/chat").status_code == 200
        cookie = client.cookies[SESSION_COOKIE]

    replacement = TEST_SECRET + "-new" if rotated == "session_secret" else json.dumps({"reader": TEST_KEY + "-new"})
    (production / rotated).write_text(replacement, encoding="utf-8")
    with TestClient(create_app(), base_url="https://testserver") as client:
        client.cookies.set(SESSION_COOKIE, cookie)
        assert client.get("/api/v1/chat").status_code == 401


def test_unknown_mode_is_not_development(monkeypatch):
    monkeypatch.setenv("APP_ENV", "prod")
    with pytest.raises(ValueError, match="APP_ENV"):
        Settings()


def test_production_behind_tls_proxy(production):
    with TestClient(create_app()) as client:
        assert client.get("/").status_code == 200
        assert client.get("/assets/chat.js").status_code == 200
        assert client.get("/assets/chat.css").status_code == 200
        login = client.post("/api/v1/chat/session", headers={"Authorization": f"Bearer {TEST_KEY}"})
        assert "Secure" in login.headers["set-cookie"]
        assert client.get("/api/v1/chat").status_code == 401
