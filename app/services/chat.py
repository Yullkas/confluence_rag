import asyncio
import logging
from collections.abc import Awaitable, Callable
from contextlib import contextmanager
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Protocol, cast
from uuid import UUID, uuid4

from app.errors import ChatConflict, ChatNotFound, DependencyError, DependencyTimeout, DependencyUnavailable
from app.history import ChatHistory, ChatSummary, HistoryTurn, StoredTurn
from app.repositories.chunks import Chunk
from app.services.prompts import (
    CITATION, COMPACT_HISTORY_TURN_CHARS, FOLLOWUP_FORMAT, HISTORY_TURN_CHARS, NO_ANSWER,
    NO_EVIDENCE, OUT_OF_SCOPE_ANSWER, SCOPE_FORMAT, SCOPE_PROMPT, build_messages, prompt_messages,
)
from app.telemetry import elapsed_ms, log_event, request_id_var
from app.vectors import normalize_embedding

logger = logging.getLogger(__name__)


ContextCallback = Callable[[tuple[int, ...]], None]
PassagesCallback = Callable[[tuple[Chunk, ...]], None]


class Embeddings(Protocol):
    async def embed_query(self, query: str) -> list[float]: ...


class ChunkSearch(Protocol):
    async def search(
        self, vector: list[float], top_k: int, max_distance: float | None, query: str,
    ) -> list[Chunk]: ...


class Generation(Protocol):
    async def check_scope(self, messages: list[dict[str, str]]) -> bool: ...

    async def resolve_question(self, messages: list[dict[str, str]]) -> str | None: ...

    async def count_tokens(self, messages: list[dict[str, str]]) -> int: ...

    async def generate(self, messages: list[dict[str, str]]) -> str: ...


@dataclass(frozen=True)
class ChatResult:
    answer: str
    sources: list[Chunk]
    chat_id: UUID | None = None
    message_id: UUID | None = None


@contextmanager
def measure_stage(metrics: dict[str, object], stage: str):
    started = perf_counter()
    try:
        yield
    except BaseException:
        metrics["error_stage"] = stage
        raise
    finally:
        metrics[f"{stage}_duration_ms"] = elapsed_ms(started)


class ChatService:
    def __init__(
        self, embeddings: Embeddings, repository: ChunkSearch, generation: Generation, *,
        scope_description: str, dimension: int, top_k: int, max_cosine_distance: float | None,
        max_prompt_tokens: int, request_timeout: float,
        history: ChatHistory | None = None,
        scope: Generation | None = None,
    ):
        self.embeddings = embeddings
        self.repository = repository
        self.generation = generation
        self.scope = scope
        self.scope_prompt = SCOPE_PROMPT.format(scope_description=scope_description)
        self.dimension = dimension
        self.top_k = top_k
        self.max_cosine_distance = max_cosine_distance
        self.max_prompt_tokens = max_prompt_tokens
        self.request_timeout = request_timeout
        self.history = history

    async def answer(
        self, question: str, request_id: str, *, on_context: ContextCallback | None = None,
        on_passages: PassagesCallback | None = None,
        owner: str | None = None, chat_id: UUID | None = None, message_id: UUID | None = None,
        queue_wait: float = 0,
    ) -> ChatResult:
        started = perf_counter()
        metrics: dict[str, object] = {
            "request_id": request_id,
            "embedding_model": getattr(self.embeddings, "model", None),
            "generation_model": getattr(self.generation, "model", None),
            "embedding_dimension": self.dimension,
            "question_chars": len(question),
            "top_k": self.top_k,
            "search_mode": getattr(self.repository, "search_mode", None),
            "max_cosine_distance": self.max_cosine_distance,
            "max_prompt_tokens": self.max_prompt_tokens,
            "request_timeout_s": self.request_timeout,
            "queue_wait_ms": round(queue_wait * 1000, 3),
        }
        request_scope = request_id_var.set(request_id)
        try:
            result = await asyncio.wait_for(
                self._answer_in_chat(question, metrics, on_context, on_passages, owner, chat_id, message_id),
                self.request_timeout - queue_wait,
            )
            metrics.update(answer_chars=len(result.answer), source_count=len(result.sources))
            return result
        except asyncio.TimeoutError as exc:
            metrics.update(outcome="error", error_code="request_timeout")
            raise DependencyTimeout("request_timeout") from exc
        except DependencyError as exc:
            metrics.update(outcome="error", error_code=exc.code)
            raise
        except (ChatNotFound, ChatConflict) as exc:
            metrics.update(outcome="chat_not_found" if isinstance(exc, ChatNotFound) else "chat_conflict",
                           error_code=exc.code)
            raise
        except asyncio.CancelledError:
            metrics.update(outcome="cancelled", error_code="cancelled")
            raise
        except Exception:
            metrics.update(outcome="error", error_code="internal_error")
            raise
        finally:
            request_id_var.reset(request_scope)
            level = logging.WARNING if metrics.get("outcome") == "error" else logging.INFO
            log_event(logger, "chat_completed", level=level, duration_ms=elapsed_ms(started), **metrics)

    async def delete_chat(self, owner: str, chat_id: UUID) -> None:
        if self.history is None:
            raise DependencyUnavailable("chat_history_disabled")
        await self.history.delete(owner, chat_id)

    async def list_chats(self, owner: str) -> list[ChatSummary]:
        return await self.history.list_chats(owner) if self.history is not None else []

    async def get_chat_turns(self, owner: str, chat_id: UUID) -> list[StoredTurn]:
        if self.history is None:
            raise ChatNotFound
        return await self.history.get_turns(owner, chat_id)

    async def _answer_in_chat(
        self, question: str, metrics: dict[str, object], on_context: ContextCallback | None,
        on_passages: PassagesCallback | None,
        owner: str | None, chat_id: UUID | None, message_id: UUID | None,
    ) -> ChatResult:
        if self.history is None or owner is None:
            if chat_id is not None or message_id is not None:
                raise DependencyUnavailable("chat_history_disabled")
            return await self._answer(question, metrics, on_context, on_passages, [])

        message_id = message_id or uuid4()
        revision = ""
        turns = []
        if chat_id is not None:
            with measure_stage(metrics, "history_load"):
                snapshot = await self.history.load(owner, chat_id, message_id)
            if snapshot is None:
                raise ChatNotFound
            if snapshot.replay is not None:
                if snapshot.replay.question != question:
                    raise ChatConflict("message_id_conflict")
                metrics["outcome"] = "replayed"
                return ChatResult(snapshot.replay.answer, snapshot.replay.sources, chat_id, message_id)
            revision, turns = snapshot.revision, snapshot.turns
        else:
            chat_id = uuid4()

        history = [
            {
                "question": turn.question[:HISTORY_TURN_CHARS],
                "answer": CITATION.sub("", turn.answer).strip()[:HISTORY_TURN_CHARS],
            }
            for turn in turns
        ]
        result = await self._answer(question, metrics, on_context, on_passages, history)
        with measure_stage(metrics, "history_save"):
            await self.history.append(
                owner, chat_id, message_id, revision, HistoryTurn(question, result.answer, result.sources),
            )
        return replace(result, chat_id=chat_id, message_id=message_id)

    async def _resolve_question(self, question: str, history: list[dict[str, str]]) -> str | None:
        scope = self.scope if self.scope is not None else self.generation
        if not history:
            messages = prompt_messages(self.scope_prompt + SCOPE_FORMAT, {"question": question})
            return question if await scope.check_scope(messages) else None

        candidates = [history[index:] for index in range(len(history))]
        latest = history[-1]
        compact = {key: value[:COMPACT_HISTORY_TURN_CHARS] for key, value in latest.items()}
        if compact != latest:
            candidates.append([compact])
        for context in candidates:
            messages = prompt_messages(
                self.scope_prompt + FOLLOWUP_FORMAT, {"question": question, "history": context},
            )
            if await scope.count_tokens(messages) <= self.max_prompt_tokens:
                return await scope.resolve_question(messages)
        raise DependencyUnavailable("scope_check_context_over_budget")

    async def _answer(
        self, question: str, metrics: dict[str, object], on_context: ContextCallback | None,
        on_passages: PassagesCallback | None,
        history: list[dict[str, str]],
    ) -> ChatResult:
        with measure_stage(metrics, "scope_check"):
            search_query = await self._resolve_question(question, history)
        if search_query is None:
            metrics["outcome"] = "out_of_scope"
            return ChatResult(OUT_OF_SCOPE_ANSWER, [])

        chunks = await self.retrieve(search_query, metrics)
        metrics.update(nonempty_chunks=len(chunks), context_chunks=0)
        if not chunks:
            metrics["outcome"] = "no_relevant_chunks"
            return ChatResult(NO_ANSWER, [])

        with measure_stage(metrics, "context"):
            metrics["tokenize_calls"] = 0
            messages, selected, used_history = await fit_context(
                question, chunks, metrics, history, self.generation.count_tokens, self.max_prompt_tokens,
            )
            if not selected and history:
                messages, selected, used_history = await fit_context(
                    question, chunks, metrics, [], self.generation.count_tokens, self.max_prompt_tokens,
                )
        metrics["context_chunks"] = len(selected)
        if not selected:
            metrics["outcome"] = "context_over_budget"
            return ChatResult(NO_ANSWER, [])

        with measure_stage(metrics, "generation"):
            if on_context is not None:
                on_context(tuple(chunk.chunk_id for chunk in selected))
            if on_passages is not None:
                on_passages(tuple(selected))
            return await generate_answer(
                self.generation, question, messages, selected, used_history, self.max_prompt_tokens, metrics,
            )

    async def retrieve(self, search_query: str, metrics: dict[str, object]) -> list[Chunk]:
        with measure_stage(metrics, "embedding"):
            vector = normalize_embedding(await self.embeddings.embed_query(search_query), self.dimension)

        with measure_stage(metrics, "search"):
            chunks = await self.repository.search(vector, self.top_k, self.max_cosine_distance, search_query)
        distances = [chunk.cosine_distance for chunk in chunks if chunk.cosine_distance is not None]
        metrics.update(
            retrieved_chunks=len(chunks),
            retrieved_articles=len({chunk.article_id for chunk in chunks}),
            best_cosine_distance=min(distances, default=None),
            worst_cosine_distance=max(distances, default=None),
        )
        return [chunk for chunk in chunks if chunk.text.strip()]


async def generate_answer(
    generation: Generation, question: str, messages: list[dict[str, str]], selected: list[Chunk],
    used_history: list[dict[str, str]], max_prompt_tokens: int, metrics: dict[str, object],
) -> ChatResult:
    """Генерация с повтором при обрезке и проверкой ссылок на выбранные фрагменты."""
    metrics["generation_attempts"] = 1
    try:
        answer = await generation.generate(messages)
    except DependencyUnavailable as exc:
        if exc.code != "generation_output_limit":
            raise
        compact_messages = build_messages(question, selected, compact=True, history=used_history)
        metrics["tokenize_calls"] = cast(int, metrics["tokenize_calls"]) + 1
        compact_tokens = await generation.count_tokens(compact_messages)
        metrics["compact_prompt_tokens"] = compact_tokens
        if compact_tokens > max_prompt_tokens:
            raise
        metrics["generation_attempts"] = 2
        answer = await generation.generate(compact_messages)

    return _validate_answer(answer, selected, metrics)


def _validate_answer(answer: str, selected: list[Chunk], metrics: dict[str, object]) -> ChatResult:
    body, _, last_line = answer.rpartition("\n")
    if last_line.strip() in {NO_EVIDENCE, NO_ANSWER}:
        # При явном отказе не показываем пояснения без источников.
        if "[chunk:" not in body.lower():
            metrics["outcome"] = "model_abstained"
            return ChatResult(NO_ANSWER, [])
        answer = body.rstrip()

    by_id = {str(chunk.chunk_id): chunk for chunk in selected}
    cited = dict.fromkeys(CITATION.findall(answer))
    if not cited or cited.keys() - by_id.keys() or "[chunk:" in CITATION.sub("", answer).lower():
        raise DependencyUnavailable("generation_invalid_citations")
    metrics["outcome"] = "answered"
    return ChatResult(answer, [by_id[chunk_id] for chunk_id in cited])


async def fit_context(
    question: str, chunks: list[Chunk], metrics: dict[str, object], history: list[dict[str, str]],
    count_tokens: Callable[[list[dict[str, str]]], Awaitable[int]], max_prompt_tokens: int,
) -> tuple[list[dict[str, str]], list[Chunk], list[dict[str, str]]]:
    messages = build_messages(question, chunks, history=history)
    metrics["tokenize_calls"] = cast(int, metrics["tokenize_calls"]) + 1
    prompt_tokens = await count_tokens(messages)
    if prompt_tokens <= max_prompt_tokens:
        metrics["context_prompt_tokens"] = prompt_tokens
        return messages, chunks, history

    # При неизменной истории полный набор уже проверен и не помещается.
    same_history = len(history) <= 1
    history = history[-1:]
    selected: list[Chunk] = []
    messages = []
    for chunk in chunks:
        if same_history and len(selected) + 1 == len(chunks):
            break
        candidate = build_messages(question, [*selected, chunk], history=history)
        metrics["tokenize_calls"] = cast(int, metrics["tokenize_calls"]) + 1
        prompt_tokens = await count_tokens(candidate)
        if prompt_tokens <= max_prompt_tokens:
            selected.append(chunk)
            messages = candidate
            metrics["context_prompt_tokens"] = prompt_tokens
    return messages, selected, history
