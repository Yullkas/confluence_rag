"""Проверки очереди, квот и лимитов моделей без сети и GPU."""

import asyncio
from collections import Counter
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.clients.http import ModelSlots, post_json
from app.config import Settings
from app.errors import DependencyTimeout, DependencyUnavailable, LoadRejected
from app.main import create_app
from app.services.chat import ChatResult, ChatService
from app.services.load import ChatAdmission

KEYS = {name: f"test-only-chat-key-for-load-{name}" for name in ("alice", "bob", "carol")}
CHAT = "/api/v1/chat"


def settings(**overrides):
    return Settings(
        _env_file=None, database_url="postgresql://reader@localhost/test", chat_api_keys=KEYS,
        **overrides,
    )


def ask(client, owner="alice", **headers):
    return client.post(
        CHAT, json={"message": "Вопрос"},
        headers={"Authorization": f"Bearer {KEYS[owner]}", **headers},
    )


def test_sliding_limits_apply_across_cookie_and_key_and_expire(monkeypatch):
    now = 0.0
    monkeypatch.setattr("app.services.load.monotonic", lambda: now)
    service = SimpleNamespace(answer=AsyncMock(return_value=ChatResult("ok", [])))
    with TestClient(create_app(settings(chat_user_rpm=1, chat_ip_rpm=2), service)) as client:
        assert client.post(CHAT, json={"message": "x"}).status_code == 401
        assert client.post(CHAT, json={"message": ""}, headers={
            "Authorization": f"Bearer {KEYS['alice']}",
        }).status_code == 422
        assert ask(client).status_code == 200
        assert client.post(f"{CHAT}/session", headers={"Authorization": f"Bearer {KEYS['alice']}"}).status_code == 204
        now = 10.1
        blocked = client.post(CHAT, json={"message": "x"})
        assert blocked.status_code == 429
        assert blocked.headers["retry-after"] == "50"
        assert blocked.json()["detail"]["code"] == "rate_limited"
        assert ask(client, "bob").status_code == 200
        assert ask(client, "carol", **{"X-Forwarded-For": "192.0.2.1"}).status_code == 429
        assert client.get("/health/live").status_code == 200
        assert service.answer.await_count == 2
        now = 60.0
        assert ask(client).status_code == 200


@pytest.mark.parametrize(("capacity", "code"), [(0, "queue_full"), (1, "queue_timeout")])
def test_http_rejects_busy_user_and_overflow_before_chat(capacity, code):
    service = SimpleNamespace(answer=AsyncMock(return_value=ChatResult("ok", [])))
    config = settings(chat_max_concurrent=1, chat_queue_size=capacity, chat_queue_timeout=0.03)
    app = create_app(config, service)
    with TestClient(app) as client:
        slot = app.state.admission.admit("alice", "localhost")
        client.portal.call(slot.__aenter__)
        try:
            busy = ask(client)
            assert busy.status_code == 429
            assert busy.json()["detail"]["code"] == "user_busy"
            refused = ask(client, "bob")
            assert refused.status_code == 503
            assert refused.json()["detail"]["code"] == code
            assert int(refused.headers["retry-after"]) > 0
            service.answer.assert_not_awaited()
        finally:
            client.portal.call(slot.__aexit__, None, None, None)
        assert ask(client, "bob").status_code == 200


def test_fifo_and_cancellation_before_and_after_slot_handoff():
    async def run():
        gate = ChatAdmission(settings(chat_max_concurrent=1, chat_queue_size=3))
        order = []

        async def submit(name):
            async with gate.admit(name, "localhost"):
                order.append(name)

        async with gate.admit("active", "localhost"):
            tasks = [asyncio.create_task(submit(name)) for name in ("first", "second", "third")]
            await asyncio.sleep(0)
            with pytest.raises(LoadRejected, match="queue_full"):
                await submit("overflow")
            tasks[1].cancel()
            with pytest.raises(asyncio.CancelledError):
                await tasks[1]
            last = asyncio.create_task(submit("second"))
            await asyncio.sleep(0)
        # Отмена сразу после передачи места, до возобновления первой задачи.
        tasks[0].cancel()
        with pytest.raises(asyncio.CancelledError):
            await tasks[0]
        await asyncio.gather(tasks[2], last)
        assert order == ["third", "second"]
        with pytest.raises(RuntimeError):
            async with gate.admit("active", "localhost"):
                raise RuntimeError()
        await submit("active")

    asyncio.run(asyncio.wait_for(run(), 2))


def test_queue_wait_reduces_total_request_budget():
    generation = SimpleNamespace(check_scope=AsyncMock(return_value=False))
    service = ChatService(
        None, None, generation, scope_description="test", dimension=2, top_k=1,
        max_cosine_distance=None, max_prompt_tokens=500, request_timeout=1,
    )
    with pytest.raises(DependencyTimeout, match="request_timeout"):
        asyncio.run(service.answer("x", "test", queue_wait=1))
    generation.check_scope.assert_not_awaited()


@pytest.mark.parametrize(("total", "generation"), [(2, 2), (2, 1), (1, 2)])
def test_parallel_requests_to_model_adapters_share_gpu_limit(monkeypatch, total, generation):
    from app import runtime

    async def run():
        active = Counter()
        peak = Counter()

        async def provider(request):
            name = request.url.host
            for key in ("total", name):
                active[key] += 1
                peak[key] = max(peak[key], active[key])
            await asyncio.sleep(0.01)
            active[name] -= 1
            active["total"] -= 1
            if request.url.path == "/v1/embeddings":
                return httpx.Response(200, json={"data": [{"embedding": [1.0, 0.0]}]})
            if request.url.path == "/tokenize":
                return httpx.Response(200, json={"count": 10})
            return httpx.Response(200, json={"choices": [{
                "message": {"content": "IN_SCOPE"}, "finish_reason": "stop",
            }]})

        def client(base_url, key, timeout):
            return httpx.AsyncClient(base_url=base_url, transport=httpx.MockTransport(provider))

        monkeypatch.setattr(runtime, "model_client", client)
        config = settings(
            embedding_base_url="http://embed", generation_base_url="http://generate",
            gpu_max_concurrent=total, generation_max_concurrent=generation, embedding_max_concurrent=1,
        )
        async with runtime.open_runtime(config) as resources:
            service = resources.create_service(1, 100)
            model = service.generation
            await asyncio.gather(
                service.embeddings.embed_query("a"), service.embeddings.embed_query("b"),
                model.check_scope([]), model.count_tokens([]), model.generate([]),
            )
            await asyncio.gather(model.check_scope([]), model.count_tokens([]), model.generate([]))
        assert peak == {"total": total, "embed": 1, "generate": min(total, generation)}

    asyncio.run(run())


def test_model_capacity_restored_after_failure_or_cancellation():
    async def run():
        shared = asyncio.Semaphore(1)
        slots = ModelSlots(1, shared)
        started = asyncio.Event()

        async def provider(request):
            if request.url.path == "/slow":
                started.set()
                await asyncio.sleep(10)
            if request.url.path == "/fail":
                return httpx.Response(503)
            return httpx.Response(200, json={"ok": True})

        async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(provider)) as client:
            slow = asyncio.create_task(post_json(client, "slow", {}, 5, "generation", slots))
            await started.wait()
            slow.cancel()
            with pytest.raises(asyncio.CancelledError):
                await slow
            with pytest.raises(DependencyUnavailable):
                await post_json(client, "fail", {}, 1, "generation", slots)
            assert await post_json(client, "ok", {}, 1, "generation", slots) == {"ok": True}

    asyncio.run(asyncio.wait_for(run(), 2))


@pytest.mark.parametrize("field", [
    "chat_ip_rpm", "chat_user_rpm", "chat_max_concurrent", "chat_max_per_user", "chat_queue_timeout",
    "gpu_max_concurrent", "embedding_max_concurrent", "generation_max_concurrent",
])
def test_limits_must_be_positive(field):
    with pytest.raises(ValidationError, match=field):
        settings(**{field: 0})
