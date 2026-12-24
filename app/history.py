from dataclasses import dataclass
from datetime import datetime
from typing import Protocol
from uuid import UUID

from app.repositories.chunks import Chunk


@dataclass(frozen=True)
class HistoryTurn:
    question: str
    answer: str
    sources: list[Chunk]


@dataclass(frozen=True)
class HistorySnapshot:
    revision: str
    turns: list[HistoryTurn]
    replay: HistoryTurn | None


@dataclass(frozen=True)
class ChatSummary:
    chat_id: UUID
    title: str
    updated_at: datetime | None


@dataclass(frozen=True)
class StoredTurn:
    message_id: UUID
    turn: HistoryTurn
    created_at: datetime | None


class ChatHistory(Protocol):
    async def list_chats(self, owner: str) -> list[ChatSummary]: ...

    async def get_turns(self, owner: str, chat_id: UUID) -> list[StoredTurn]: ...

    async def load(self, owner: str, chat_id: UUID, message_id: UUID) -> HistorySnapshot | None: ...

    async def append(
        self, owner: str, chat_id: UUID, message_id: UUID, revision: str, turn: HistoryTurn,
    ) -> None: ...

    async def delete(self, owner: str, chat_id: UUID) -> None: ...
