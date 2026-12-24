"""Лимиты одного процесса API. Изменения счётчиков выполняются без переключения задач."""

import asyncio
from collections import Counter, deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from math import ceil
from time import monotonic

from app.config import Settings
from app.errors import LoadRejected


class SlidingWindow:
    """Хранит только принятые за последнюю минуту запросы."""

    def __init__(self, limit: int):
        self._limit = limit
        self._events: deque[tuple[float, str]] = deque()
        self._by_key: dict[str, deque[float]] = {}

    def retry_after(self, key: str, now: float) -> int:
        while self._events and self._events[0][0] <= now - 60:
            _, expired = self._events.popleft()
            times = self._by_key[expired]
            times.popleft()
            if not times:
                del self._by_key[expired]
        times = self._by_key.get(key)
        if times and len(times) >= self._limit:
            return max(1, ceil(times[0] + 60 - now))
        return 0

    def record(self, key: str, now: float) -> None:
        self._events.append((now, key))
        self._by_key.setdefault(key, deque()).append(now)


class ChatAdmission:
    def __init__(self, config: Settings):
        self._users = SlidingWindow(config.chat_user_rpm)
        self._addresses = SlidingWindow(config.chat_ip_rpm)
        self._per_user = config.chat_max_per_user
        self._owners: Counter[str] = Counter()
        self._available = config.chat_max_concurrent
        self._capacity = config.chat_queue_size
        self._timeout = min(config.chat_queue_timeout, config.request_timeout)
        self._waiting: deque[asyncio.Future[None]] = deque()

    def _release(self) -> None:
        # Передаём место первому ожидающему до приёма новых запросов.
        if self._waiting:
            self._waiting.popleft().set_result(None)
        else:
            self._available += 1

    async def _acquire(self) -> None:
        if self._available:
            self._available -= 1
            return

        ticket = asyncio.get_running_loop().create_future()
        self._waiting.append(ticket)
        try:
            # wait не отменяет ticket при тайм-ауте или отмене HTTP-запроса.
            done, _ = await asyncio.wait([ticket], timeout=self._timeout)
            if not done:
                raise LoadRejected("queue_timeout", 2)
        except BaseException:
            if ticket.done():
                self._release()
            else:
                self._waiting.remove(ticket)
            raise

    @asynccontextmanager
    async def admit(self, owner: str, address: str) -> AsyncIterator[float]:
        now = monotonic()
        retry = max(self._users.retry_after(owner, now), self._addresses.retry_after(address, now))
        if retry:
            raise LoadRejected("rate_limited", retry)
        if self._owners[owner] >= self._per_user:
            raise LoadRejected("user_busy", 1)
        if not self._available and len(self._waiting) >= self._capacity:
            raise LoadRejected("queue_full", 2)

        self._users.record(owner, now)
        self._addresses.record(address, now)
        self._owners[owner] += 1
        try:
            await self._acquire()
            try:
                yield monotonic() - now
            finally:
                self._release()
        finally:
            self._owners[owner] -= 1
            if not self._owners[owner]:
                del self._owners[owner]
