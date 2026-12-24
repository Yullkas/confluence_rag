import asyncio
import logging
from contextlib import asynccontextmanager, nullcontext
from time import perf_counter

import httpx
from pydantic import SecretStr

from app.errors import DependencyTimeout, DependencyUnavailable
from app.telemetry import elapsed_ms, log_event, request_id_var

logger = logging.getLogger(__name__)


class ModelSlots:
    """Лимит одного адаптера и общий лимит обоих клиентов моделей."""

    def __init__(self, limit: int, shared: asyncio.Semaphore):
        self._local = asyncio.Semaphore(limit)
        self._shared = shared

    @asynccontextmanager
    async def acquire(self, stage: str):
        started = perf_counter()
        # Запросы к занятой модели не должны резервировать общие места.
        async with self._local, self._shared:
            log_event(
                logger, "model_slot_acquired", request_id=request_id_var.get(),
                stage=stage, wait_ms=elapsed_ms(started),
            )
            yield


def model_client(base_url: str, key: SecretStr | None, timeout: float) -> httpx.AsyncClient:
    headers = {"Authorization": f"Bearer {key.get_secret_value()}"} if key else {}
    return httpx.AsyncClient(base_url=base_url, timeout=timeout, headers=headers, trust_env=False)


async def model_available(client: httpx.AsyncClient, model: str, *additional: str) -> bool:
    try:
        response = await client.get("/v1/models")
        if response.status_code in {408, 504}:
            raise DependencyTimeout("model_list_timeout")
        response.raise_for_status()
        payload = response.json()
    except httpx.TimeoutException as exc:
        raise DependencyTimeout("model_list_timeout") from exc
    except (httpx.HTTPError, ValueError):
        return False
    models = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        return False
    ids = {item["id"] for item in models if isinstance(item, dict) and isinstance(item.get("id"), str)}
    return {model, *additional} <= ids


async def post_json(
    client: httpx.AsyncClient, path: str, payload: dict, timeout: float, stage: str,
    slots: ModelSlots | None = None,
) -> object:
    try:
        async with slots.acquire(stage) if slots else nullcontext():
            response = await asyncio.wait_for(client.post(path, json=payload), timeout=timeout)
        response.raise_for_status()
    except (asyncio.TimeoutError, httpx.TimeoutException) as exc:
        raise DependencyTimeout(f"{stage}_timeout") from exc
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code in {408, 504}:
            raise DependencyTimeout(f"{stage}_timeout") from exc
        raise DependencyUnavailable(f"{stage}_unavailable") from exc
    except httpx.RequestError as exc:
        raise DependencyUnavailable(f"{stage}_unavailable") from exc

    try:
        return response.json()
    except ValueError as exc:
        raise DependencyUnavailable(f"{stage}_invalid_response") from exc
