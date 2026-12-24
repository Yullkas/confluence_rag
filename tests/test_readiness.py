import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi.testclient import TestClient

from app import runtime
from app.config import EPOCH_1_LORA, QWEN_BASE, RETRIEVAL_LORA, Settings
from app.main import create_app
from app.services.readiness import Readiness


@pytest.fixture
def settings(monkeypatch):
    monkeypatch.setenv("APP_ENV", "development")
    return Settings(
        _env_file=None, database_url="postgresql://reader:password@db/test",
        chat_api_keys={"reader": "test-key-for-health-endpoints"},
        embedding_base_url="http://embedding.test", generation_base_url="http://generation.test",
        embedding_model="embed", generation_model="generate", redis_url=None,
    )


@pytest.mark.parametrize("with_redis", [False, True])
def test_ready_uses_open_clients_only_and_liveness_is_independent(settings, monkeypatch, with_redis):
    pool = SimpleNamespace(execute=AsyncMock())
    redis = SimpleNamespace(ping=AsyncMock(return_value=True), aclose=AsyncMock())
    requests = []

    @asynccontextmanager
    async def open_pool(*args, **kwargs):
        yield pool

    def handle(request):
        requests.append((request.method, request.url.host, request.url.path))
        name = "embed" if request.url.host == "embedding.test" else "generate"
        return httpx.Response(200, json={"data": [{"id": name}]})

    def client(base_url, key, timeout):
        return httpx.AsyncClient(base_url=base_url, transport=httpx.MockTransport(handle))

    monkeypatch.setattr(runtime.asyncpg, "create_pool", open_pool)
    monkeypatch.setattr(runtime, "model_client", client)
    monkeypatch.setattr(runtime.Redis, "from_url", lambda *args, **kwargs: redis)
    if with_redis:
        settings = settings.model_copy(update={"redis_url": "redis://redis/0"})
    with TestClient(create_app(settings)) as api:
        assert api.get("/health/live").json() == {"status": "ok"}
        pool.execute.assert_not_awaited()
        redis.ping.assert_not_awaited()
        assert not requests
        response = api.get("/health/ready")
        expected = {"postgres": "ok", "embedding": "ok", "generation": "ok"}
        if with_redis:
            expected["redis"] = "ok"
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"
        assert response.json() == {"status": "ready", "checks": expected}
        assert api.get("/health/ready").json() == response.json()

    pool.execute.assert_awaited_once()
    assert redis.ping.await_count == redis.aclose.await_count == int(with_redis)
    assert sorted(requests) == [
        ("GET", "embedding.test", "/v1/models"), ("GET", "generation.test", "/v1/models"),
    ]


@pytest.mark.parametrize("payload", [
    {"data": [{"id": "different"}]}, {"data": "invalid"}, None, [],
])
def test_model_list_must_match_configured_model(payload):
    async def run():
        transport = httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
        async with httpx.AsyncClient(base_url="http://model.test", transport=transport) as client:
            assert not await runtime.model_available(client, "expected")

    asyncio.run(run())


@pytest.mark.parametrize("model", ["Qwen3-4B-LoRA-epoch-1", RETRIEVAL_LORA])
def test_answer_lora_keeps_scope_on_base(monkeypatch, model):
    monkeypatch.delenv("GENERATION_MODEL", raising=False)
    if model == RETRIEVAL_LORA:
        monkeypatch.setenv("GENERATION_MODEL", model)
    config = Settings(_env_file=None, database_url="postgresql://reader:password@db/test",
                      chat_api_keys={"reader": "test-key-for-health-endpoints"})
    assert config.generation_model == model
    assert config.scope_model == QWEN_BASE
    calls = []

    @asynccontextmanager
    async def open_pool(*args, **kwargs):
        yield SimpleNamespace()

    def handle(request):
        payload = json.loads(request.content)
        calls.append((request.url.path, payload["model"]))
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"count": 20})
        text = next(answers)
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": text}}]})

    answers = iter(["IN_SCOPE", "IN_SCOPE\nУточнённый вопрос", "Ответ [chunk:42]."])
    monkeypatch.setattr(runtime.asyncpg, "create_pool", open_pool)
    monkeypatch.setattr(runtime, "model_client", lambda url, *_: httpx.AsyncClient(
        base_url=url, transport=httpx.MockTransport(handle),
    ))

    async def run():
        async with runtime.open_runtime(config) as resources:
            service = resources.create_service(4, 8000)
            assert service.scope.slots is service.generation.slots
            assert await service._resolve_question("Вопрос", []) == "Вопрос"
            history = [{"question": "Вопрос", "answer": "Ответ"}]
            assert await service._resolve_question("А срок?", history) == "Уточнённый вопрос"
            await service.generation.count_tokens([])
            assert await service.generation.generate([]) == "Ответ [chunk:42]."

    asyncio.run(run())
    assert calls == [
        ("/v1/chat/completions", QWEN_BASE), ("/tokenize", QWEN_BASE),
        ("/v1/chat/completions", QWEN_BASE), ("/tokenize", model),
        ("/v1/chat/completions", model),
    ]


@pytest.mark.parametrize("names, ready", [
    ([QWEN_BASE], False), ([EPOCH_1_LORA], False), ([QWEN_BASE, RETRIEVAL_LORA], False),
    ([QWEN_BASE, EPOCH_1_LORA], True),
])
def test_readiness_requires_both_lora_and_base(names, ready):
    async def run():
        transport = httpx.MockTransport(lambda _: httpx.Response(200, json={"data": [{"id": n} for n in names]}))
        async with httpx.AsyncClient(base_url="http://model.test", transport=transport) as client:
            assert await runtime.model_available(client, EPOCH_1_LORA, QWEN_BASE) is ready
    asyncio.run(run())


@pytest.mark.parametrize("name", ["postgres", "generation", "embedding", "redis"])
def test_failed_check_is_safe_and_does_not_break_liveness(settings, name, caplog):
    private = "private-connection-string"
    checks = {key: AsyncMock(return_value=True) for key in ("postgres", "generation", "embedding", "redis")}
    checks[name].side_effect = OSError(private)
    with TestClient(create_app(settings, readiness=Readiness(checks, 1))) as api:
        response = api.get("/health/ready")
        assert response.status_code == 503
        assert response.json()["status"] == "not_ready"
        assert response.json()["checks"][name] == "unavailable"
        assert private not in response.text + caplog.text
        assert response.headers["x-request-id"]
        assert api.get("/health/live").status_code == 200


def test_timeout_cancels_slow_probe_and_preserves_other_results(settings):
    async def slow():
        await asyncio.sleep(10)

    monitor = Readiness({"generation": slow, "postgres": AsyncMock(return_value=True)}, 0.02)
    with TestClient(create_app(settings, readiness=monitor)) as api:
        response = api.get("/health/ready")
        assert response.status_code == 504
        assert response.json()["checks"] == {"generation": "timeout", "postgres": "ok"}


def test_checks_are_parallel_coalesced_and_recover_after_cache_expiry(monkeypatch):
    async def run():
        start = asyncio.Event()
        calls = []

        async def first():
            calls.append(1)
            await start.wait()
            return len(calls) > 2

        async def second():
            calls.append(2)
            start.set()
            return True

        monitor = Readiness({"first": first, "second": second}, 1)
        a, b = await asyncio.gather(monitor.run(), monitor.run())
        assert a == b == {"first": "unavailable", "second": "ok"}
        assert len(calls) == 2
        monkeypatch.setattr("app.services.readiness.monotonic", lambda: 10.0)
        assert await monitor.run() == {"first": "ok", "second": "ok"}

    monkeypatch.setattr("app.services.readiness.monotonic", lambda: 1.0)
    asyncio.run(run())
