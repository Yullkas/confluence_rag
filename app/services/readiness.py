"""Параллельная проверка зависимостей с общим для опросов коротким кэшем."""

import asyncio
from collections.abc import Awaitable, Callable
from time import monotonic
from typing import Literal

from app.errors import DependencyTimeout

Probe = Callable[[], Awaitable[bool]]
CheckStatus = Literal["ok", "unavailable", "timeout"]


class Readiness:
    def __init__(self, checks: dict[str, Probe], timeout: float):
        self._checks = checks
        self._timeout = timeout
        self._lock = asyncio.Lock()
        self._expires = 0.0
        self._result: dict[str, CheckStatus] = {}

    async def _probe(self, check: Probe) -> CheckStatus:
        try:
            return "ok" if await asyncio.wait_for(check(), self._timeout) else "unavailable"
        except (asyncio.TimeoutError, DependencyTimeout):
            return "timeout"
        except Exception:
            # Исключения драйверов могут содержать адреса, DSN и данные ответа.
            return "unavailable"

    async def run(self) -> dict[str, CheckStatus]:
        async with self._lock:
            if monotonic() >= self._expires:
                results = await asyncio.gather(*(self._probe(check) for check in self._checks.values()))
                self._result = dict(zip(self._checks, results))
                self._expires = monotonic() + 2
            return self._result.copy()
