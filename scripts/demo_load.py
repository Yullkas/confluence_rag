"""Локальная демонстрация HTTP-лимитов без БД, внешних моделей и реальных ключей."""

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.services.chat import ChatResult

KEY = "local-demo-key-only-for-test-client"


class DemoChat:
    def __init__(self):
        self.release = asyncio.Event()
        self.active = 0
        self.peak = 0

    async def answer(self, *args, **kwargs):
        self.active += 1
        self.peak = max(self.active, self.peak)
        try:
            await asyncio.wait_for(self.release.wait(), timeout=5)
            return ChatResult("Готово", [])
        finally:
            self.active -= 1


def main():
    logging.basicConfig(level=logging.WARNING)
    settings = Settings(
        _env_file=None, database_url="postgresql://demo@localhost/test", chat_api_keys={"demo": KEY},
        chat_max_concurrent=2, chat_queue_size=2, chat_queue_timeout=4,
        chat_max_per_user=6, chat_user_rpm=5, chat_ip_rpm=30,
    )
    service = DemoChat()
    with TestClient(create_app(settings, service)) as client:
        def send():
            return client.post(
                "/api/v1/chat", headers={"Authorization": f"Bearer {KEY}"}, json={"message": "Демо"},
            )

        # Удерживаем первые два ответа, пока очередь не заполнится и ещё два запроса не получат отказ.
        with ThreadPoolExecutor(max_workers=6) as pool:
            pending = [pool.submit(send) for _ in range(6)]
            completed = as_completed(pending, timeout=6)
            try:
                refused = [next(completed).result() for _ in range(2)]
            finally:
                client.portal.call(service.release.set)
            accepted = [item.result() for item in completed]

        if any(r.status_code != 503 or r.json()["detail"]["code"] != "queue_full" for r in refused):
            raise RuntimeError("Ожидалось два отказа из-за заполненной очереди")
        for response in accepted:
            response.raise_for_status()
        if service.peak != 2 or len(accepted) != 4:
            raise RuntimeError("Ожидалось два активных запроса и два в очереди")
        print(f"Одновременно обрабатывались {service.peak} запроса, ещё 2 дождались очереди.")
        print(f"HTTP 200 — {len(accepted)}, HTTP 503 queue_full — {len(refused)}.")

        send().raise_for_status()
        limited = send()
        if limited.status_code != 429 or limited.json()["detail"]["code"] != "rate_limited":
            raise RuntimeError("Ожидалось ограничение частоты запросов")
        print(f"После пяти принятых вопросов — HTTP 429, Retry-After {limited.headers['retry-after']} с.")


if __name__ == "__main__":
    main()
