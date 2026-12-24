import asyncio
from dataclasses import dataclass

import asyncpg

from app.errors import DependencyTimeout, DependencyUnavailable
from app.vectors import vector_literal

# PostgreSQL проверяет столбцы, права чтения и оператор pgvector без обхода индекса.
CHECK_SEARCH = """
SELECT a.id, a.title, a.url, c.id, c.chunk_text, c.embedding <=> c.embedding
FROM chunks c JOIN articles a ON a.id = c.article_id
LIMIT 0
"""


async def check_search(pool: asyncpg.Pool) -> bool:
    await pool.execute(CHECK_SEARCH)
    return True


# Parse 4096 numbers once, even when PostgreSQL switches to a generic plan.
# Both branches use the same visible rows and cosine cutoff before ranking.
_ELIGIBLE = """
WITH target AS MATERIALIZED (
    SELECT $1::text::vector AS embedding
), ranked AS MATERIALIZED (
    SELECT c.id, c.article_id, c.embedding <=> target.embedding AS distance
    FROM chunks AS c
    JOIN articles AS a ON a.id = c.article_id
    CROSS JOIN target
), eligible AS (
    SELECT id, article_id, distance
    FROM ranked
    WHERE distance BETWEEN 0 AND COALESCE($2::double precision, 2)
)
"""

SEARCH_CHUNKS = _ELIGIBLE + """
, nearest AS (
    SELECT id, article_id, distance
    FROM eligible
    ORDER BY distance, id
    LIMIT $3
)
SELECT nearest.id AS chunk_id, a.id AS article_id, a.title, a.url,
       left(c.chunk_text, $4) AS text, nearest.distance AS cosine_distance
FROM nearest
JOIN articles AS a ON a.id = nearest.article_id
JOIN chunks AS c ON c.id = nearest.id
ORDER BY nearest.distance, nearest.id
"""

# PostgreSQL renders each normalized lexeme as a quoted literal. Never cast raw
# user text to tsquery. NULL terms (stop words only) give zero lexical credit.
HYBRID_CHUNKS = _ELIGIBLE + """
, terms AS (
    SELECT string_agg(array_to_tsvector(ARRAY[word])::text, ' | ')::tsquery AS query
    FROM unnest(tsvector_to_array(to_tsvector('pg_catalog.russian', $5::text))) AS words(word)
), documents AS (
    SELECT e.id, e.distance, a.id AS article_id, a.title, a.url, left(c.chunk_text, $4) AS text,
           setweight(to_tsvector('pg_catalog.russian', a.title), 'B') ||
           to_tsvector('pg_catalog.russian', left(c.chunk_text, $4)) AS document
    FROM eligible e
    JOIN chunks c ON c.id = e.id
    JOIN articles a ON a.id = e.article_id
), scores AS (
    SELECT id, distance, article_id, title, url, text,
           COALESCE(ts_rank(document, terms.query, 1), 0) AS lexical
    FROM documents CROSS JOIN terms
), fused AS (
    SELECT *, 1.0::double precision / (10 + rank() OVER (ORDER BY distance))
           + CASE WHEN lexical > 0 THEN
               $6::double precision / (10 + rank() OVER (ORDER BY lexical DESC))
             ELSE 0 END AS score
    FROM scores
), selected AS (
    SELECT * FROM fused
    ORDER BY score DESC, distance, id
    LIMIT $3
)
SELECT id AS chunk_id, article_id, title, url, text, distance AS cosine_distance
FROM selected
ORDER BY CASE WHEN $7::boolean THEN NULL ELSE score END DESC, distance, id
"""


@dataclass(frozen=True)
class Chunk:
    chunk_id: int
    article_id: int
    title: str
    url: str
    text: str
    cosine_distance: float | None = None


class PgChunkRepository:
    def __init__(
        self, pool: asyncpg.Pool, timeout: float, max_chunk_chars: int, *, lexical_weight: float | None = None,
        order_by_distance: bool = False,
    ):
        self.pool = pool
        self.timeout = timeout
        self.max_chunk_chars = max_chunk_chars
        self.lexical_weight = lexical_weight
        self.order_by_distance = order_by_distance

    @property
    def search_mode(self) -> str:
        return "vector" if self.lexical_weight is None else "hybrid"

    async def search(
        self, vector: list[float], top_k: int, max_distance: float | None, query: str = "",
    ) -> list[Chunk]:
        params: tuple[object, ...] = (vector_literal(vector), max_distance, top_k, self.max_chunk_chars)
        sql = SEARCH_CHUNKS
        if self.lexical_weight is not None and query.strip():
            sql = HYBRID_CHUNKS
            params += (query, self.lexical_weight, self.order_by_distance)
        try:
            rows = await asyncio.wait_for(
                self.pool.fetch(sql, *params),
                timeout=self.timeout,
            )
        except (asyncio.TimeoutError, asyncpg.QueryCanceledError) as exc:
            raise DependencyTimeout("database_timeout") from exc
        except (asyncpg.PostgresError, asyncpg.InterfaceError, OSError) as exc:
            raise DependencyUnavailable("database_unavailable") from exc
        return [Chunk(**dict(row)) for row in rows]
