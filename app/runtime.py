"""Создаёт сервисы чата с общим пулом БД и клиентами моделей."""

import asyncio
from collections.abc import Callable
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from functools import partial

import asyncpg
from redis.asyncio import Redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff

from app.clients.embeddings import VllmEmbeddings
from app.clients.generation import VllmGeneration
from app.clients.http import ModelSlots, model_available, model_client
from app.config import Settings
from app.repositories.chunks import PgChunkRepository, check_search
from app.repositories.history import RedisChatHistory
from app.services.chat import ChatService
from app.services.readiness import Probe, Readiness


@dataclass(frozen=True)
class ChatRuntime:
    create_service: Callable[[int, int], ChatService]
    readiness: Readiness


@asynccontextmanager
async def open_chat_services(config: Settings):
    async with open_runtime(config) as runtime:
        yield runtime.create_service


@asynccontextmanager
async def open_runtime(config: Settings):
    async with AsyncExitStack() as stack:
        pool = await stack.enter_async_context(asyncpg.create_pool(
            str(config.database_url), min_size=0, max_size=10,
            timeout=config.db_timeout, command_timeout=config.db_timeout,
        ))
        embedding_http = await stack.enter_async_context(model_client(
            str(config.embedding_base_url), config.embedding_api_key, config.embedding_timeout,
        ))
        generation_http = await stack.enter_async_context(model_client(
            str(config.generation_base_url), config.generation_api_key,
            max(config.generation_timeout, config.tokenize_timeout),
        ))
        gpu_slots = asyncio.Semaphore(config.gpu_max_concurrent)
        embeddings = VllmEmbeddings(
            embedding_http, config.embedding_model, config.embedding_query_instruction, config.embedding_timeout,
            slots=ModelSlots(config.embedding_max_concurrent, gpu_slots),
        )
        generation_slots = ModelSlots(config.generation_max_concurrent, gpu_slots)

        def generator(model: str) -> VllmGeneration:
            return VllmGeneration(
                generation_http, model, config.tokenize_timeout, config.generation_timeout,
                config.max_answer_tokens, config.generation_enable_thinking, slots=generation_slots,
            )

        generation = generator(config.generation_model)
        scope = generator(config.scope_model) if config.scope_model != config.generation_model else None
        checks: dict[str, Probe] = {
            "postgres": partial(check_search, pool),
            "embedding": partial(model_available, embedding_http, config.embedding_model),
            "generation": partial(model_available, generation_http, config.generation_model, config.scope_model),
        }
        history = None
        if config.redis_url is not None:
            redis = Redis.from_url(
                str(config.redis_url), decode_responses=True, protocol=2, retry=Retry(NoBackoff(), 0),
                socket_connect_timeout=config.redis_timeout, socket_timeout=config.redis_timeout,
            )
            stack.push_async_callback(redis.aclose)
            history = RedisChatHistory(
                redis, config.redis_timeout, config.chat_history_ttl, config.chat_history_context_turns,
            )
            checks["redis"] = history.ping

        def create_service(top_k: int, max_chunk_chars: int) -> ChatService:
            repository = PgChunkRepository(
                pool, config.db_timeout, max_chunk_chars,
                lexical_weight=config.hybrid_weight if config.search_mode == "hybrid" else None,
                order_by_distance=config.hybrid_context_order == "distance",
            )
            return ChatService(
                embeddings, repository, generation,
                scope=scope,
                scope_description=config.chat_scope_description,
                dimension=config.embedding_dimension,
                top_k=top_k,
                max_cosine_distance=config.max_cosine_distance,
                max_prompt_tokens=config.max_prompt_tokens,
                request_timeout=config.request_timeout,
                history=history,
            )

        yield ChatRuntime(create_service, Readiness(checks, config.readiness_timeout))
