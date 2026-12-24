import asyncio
import json
from collections.abc import Awaitable
from datetime import datetime, timezone
from typing import TypeVar
from uuid import UUID

from redis.asyncio import Redis
from redis.exceptions import RedisError, TimeoutError as RedisTimeout

from app.errors import ChatConflict, ChatNotFound, DependencyTimeout, DependencyUnavailable
from app.history import ChatSummary, HistorySnapshot, HistoryTurn, StoredTurn
from app.repositories.chunks import Chunk

# Каждый диалог хранится в одном хэше. Поле recent задаёт порядок последних реплик.
# Остальные поля именуются по message_id и сохраняются до удаления диалога.
LOAD = """
local recent = redis.call('HGET', KEYS[1], 'recent')
if not recent then return {} end
local replay = redis.call('HGET', KEYS[1], ARGV[1])
if replay then return {recent, replay, {}} end
local ids = cjson.decode(recent)
local first = math.max(1, #ids - tonumber(ARGV[2]) + 1)
return {recent, false, redis.call('HMGET', KEYS[1], unpack(ids, first))}
"""

APPEND = """
local recent = redis.call('HGET', KEYS[1], 'recent')
if not recent and ARGV[1] ~= '' then return 0 end
if (recent or '') ~= ARGV[1] then return -1 end
local ids = recent and cjson.decode(recent) or {}
local title = redis.call('HGET', KEYS[1], 'title')
if not title then
    if recent then
        local first = cjson.decode(redis.call('HGET', KEYS[1], ids[1]))
        title = first.question
        redis.call('HSET', KEYS[1], 'legacy_recent', recent)
    else
        title = ARGV[6]
    end
end
local record = '{"position":' .. redis.call('HLEN', KEYS[1]) .. ',"turn":' .. ARGV[3] .. '}'
table.insert(ids, ARGV[2])
while #ids > tonumber(ARGV[4]) do table.remove(ids, 1) end
redis.call('HSET', KEYS[1], 'recent', cjson.encode(ids), 'title', title,
           'updated_at', ARGV[7], ARGV[2], record)
redis.call('EXPIRE', KEYS[1], ARGV[5])
return 1
"""

SUMMARY = """
local values = redis.call('HMGET', KEYS[1], 'title', 'updated_at', 'recent')
if not values[3] then return {} end
if not values[1] then
    local oldest = cjson.decode(values[3])[1]
    values[1] = cjson.decode(redis.call('HGET', KEYS[1], oldest)).question
end
return {values[1], values[2]}
"""

METADATA = {"recent", "legacy_recent", "title", "updated_at"}
T = TypeVar("T")


def _key_prefix(owner: str) -> str:
    return f"confluence-rag:chat:{owner.encode('utf-8').hex()}:"


def _key(owner: str, chat_id: UUID) -> str:
    return f"{_key_prefix(owner)}{chat_id}"


def _turn(data: dict) -> HistoryTurn:
    return HistoryTurn(
        data["question"], data["answer"], [Chunk(**source, text="") for source in data["sources"]],
    )


def _decode_turn(value: str) -> HistoryTurn:
    data = json.loads(value)
    return _turn(data.get("turn", data))


def _title(question: str) -> str:
    return " ".join(question.split())[:160]


class RedisChatHistory:
    def __init__(self, redis: Redis, timeout: float, ttl: int, context_turns: int):
        self.redis = redis
        self.timeout = timeout
        self.ttl = ttl
        self.context_turns = context_turns

    async def _run(self, operation: Awaitable[T]) -> T:
        try:
            return await asyncio.wait_for(operation, self.timeout)
        except (asyncio.TimeoutError, RedisTimeout) as exc:
            raise DependencyTimeout("redis_timeout") from exc
        except RedisError as exc:
            raise DependencyUnavailable("redis_unavailable") from exc

    async def ping(self) -> bool:
        return await self._run(self.redis.ping())

    async def _list_chats(self, owner: str) -> list[ChatSummary]:
        prefix = _key_prefix(owner)
        chats: dict[UUID, ChatSummary] = {}
        cursor = 0
        while True:
            cursor, keys = await self.redis.scan(cursor, match=f"{prefix}*", count=100)
            if keys:
                # SCAN может повторно вернуть ключ или увидеть его перед удалением.
                async with self.redis.pipeline(transaction=False) as pipeline:
                    for key in keys:
                        pipeline.eval(SUMMARY, 1, key)
                    summaries = await pipeline.execute()
                for key, summary in zip(keys, summaries):
                    if summary:
                        title, updated_at = summary
                        chat_id = UUID(key.removeprefix(prefix))
                        chats[chat_id] = ChatSummary(
                            chat_id, _title(title), datetime.fromisoformat(updated_at) if updated_at else None,
                        )
            if not cursor:
                break
        return sorted(
            chats.values(),
            key=lambda chat: (chat.updated_at.isoformat() if chat.updated_at else "", chat.chat_id),
            reverse=True,
        )

    async def list_chats(self, owner: str) -> list[ChatSummary]:
        try:
            return await self._run(self._list_chats(owner))
        except (ValueError, KeyError, TypeError) as exc:
            raise DependencyUnavailable("redis_invalid_history") from exc

    async def get_turns(self, owner: str, chat_id: UUID) -> list[StoredTurn]:
        fields = await self._run(self.redis.hgetall(_key(owner, chat_id)))
        if "recent" not in fields:
            raise ChatNotFound
        try:
            recent = json.loads(fields.get("legacy_recent", fields["recent"]))
            legacy_order = {
                message_id: index for index, message_id in enumerate(recent)
            }
            ordered = []
            for message_id, value in fields.items():
                if message_id in METADATA:
                    continue
                data = json.loads(value)
                position = data.get("position")
                turn = data.get("turn", data)
                created_at = turn.get("created_at")
                order = position if position is not None else legacy_order.get(message_id, -1)
                sort_key = (position is not None, order, message_id)
                ordered.append((sort_key, StoredTurn(
                    UUID(message_id), _turn(turn), datetime.fromisoformat(created_at) if created_at else None,
                )))
            return [turn for _, turn in sorted(ordered, key=lambda item: item[0])]
        except (ValueError, KeyError, TypeError) as exc:
            raise DependencyUnavailable("redis_invalid_history") from exc

    async def load(self, owner: str, chat_id: UUID, message_id: UUID) -> HistorySnapshot | None:
        result = await self._run(self.redis.eval(LOAD, 1, _key(owner, chat_id), str(message_id), self.context_turns))
        if not result:
            return None
        revision, replay, turns = result
        try:
            return HistorySnapshot(
                revision, [_decode_turn(turn) for turn in turns], _decode_turn(replay) if replay else None,
            )
        except (ValueError, KeyError, TypeError) as exc:
            raise DependencyUnavailable("redis_invalid_history") from exc

    async def append(
        self, owner: str, chat_id: UUID, message_id: UUID, revision: str, turn: HistoryTurn,
    ) -> None:
        created_at = datetime.now(timezone.utc).isoformat()
        data = json.dumps({
            "question": turn.question,
            "answer": turn.answer,
            "created_at": created_at,
            "sources": [
                {"article_id": c.article_id, "chunk_id": c.chunk_id, "title": c.title, "url": c.url}
                for c in turn.sources
            ],
        })
        result = await self._run(self.redis.eval(
            APPEND, 1, _key(owner, chat_id), revision, str(message_id), data,
            self.context_turns, self.ttl, _title(turn.question), created_at,
        ))
        if result == 0:
            raise ChatNotFound
        if result == -1:
            raise ChatConflict("chat_updated")

    async def delete(self, owner: str, chat_id: UUID) -> None:
        await self._run(self.redis.delete(_key(owner, chat_id)))
