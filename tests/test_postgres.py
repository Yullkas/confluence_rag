import asyncio
import os
from pathlib import Path
from uuid import uuid4

import asyncpg
import pytest

from app.repositories.chunks import PgChunkRepository, check_search

MIGRATIONS = Path(__file__).resolve().parents[1] / "migrations"


def vector(x: float, y: float) -> list[float]:
    return [x, y, *([0.0] * 4094)]


def test_search_on_original_schema_with_pgvector():
    dsn = os.getenv("TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("Set TEST_DATABASE_URL to a PostgreSQL test database with pgvector")

    async def run():
        db = await asyncpg.connect(dsn)
        transaction = db.transaction()
        await transaction.start()
        try:
            schema = f"rag_test_{uuid4().hex}"
            await db.execute(f"CREATE SCHEMA {schema}; SET LOCAL search_path TO {schema}, public")
            initial = (MIGRATIONS / "001_articles_and_chunks.sql").read_text(encoding="utf-8")
            await db.execute(initial)
            assert await check_search(db)

            async def insert_chunk(title: str, embedding: list[float]) -> tuple[int, int]:
                article_id = await db.fetchval(
                    "INSERT INTO articles (title, url, chunk_size, chunk_overlap) VALUES ($1, $2, 100, 0) "
                    "RETURNING id", title, f"https://wiki.example/{title}",
                )
                chunk_id = await db.fetchval(
                    "INSERT INTO chunks (article_id, chunk_index, chunk_text, embedding) "
                    "VALUES ($1, 0, $2, $3::text::vector) RETURNING id",
                    article_id, f"text {title}", "[" + ",".join(map(str, embedding)) + "]",
                )
                return article_id, chunk_id

            _, far = await insert_chunk("far", vector(0, 1))
            _, second = await insert_chunk("second", vector(0.8, 0.6))
            near_article, near = await insert_chunk("near", vector(1, 0))
            _, tied = await insert_chunk("tied", vector(1, 0))
            await insert_chunk("zero", vector(0, 0))

            repo = PgChunkRepository(db, timeout=3, max_chunk_chars=8)
            query = vector(1, 0)
            found = await repo.search(query, 10, None)
            assert [chunk.chunk_id for chunk in found] == [near, tied, second, far]
            assert found[0].text == "text nea"
            assert [chunk.cosine_distance for chunk in found] == pytest.approx([0, 0, 0.2, 1])
            found = await repo.search(query, 1, None)
            assert [chunk.chunk_id for chunk in found] == [near]
            found = await repo.search(query, 10, 0.21)
            assert [chunk.chunk_id for chunk in found] == [near, tied, second]

            hybrid = PgChunkRepository(db, timeout=3, max_chunk_chars=100, lexical_weight=0.5)
            for prompt in ("", "и в на", "?! | &", "unmatched", "'); DROP TABLE chunks; --"):
                found = await hybrid.search(query, 10, None, prompt)
                assert [chunk.chunk_id for chunk in found] == [near, tied, second, far]

            # A lexical match can overtake closer vectors, including outside vector top_k.
            await db.execute("UPDATE chunks SET chunk_text=$1 WHERE id=$2", "Настройка серверов DNS", second)
            found = await hybrid.search(query, 1, 0.21, "сервер не отвечает")
            assert [chunk.chunk_id for chunk in found] == [second]
            assert found[0].cosine_distance == pytest.approx(0.2)
            found = await hybrid.search(query, 10, 0.19, "DNS сервер")
            assert [chunk.chunk_id for chunk in found] == [near, tied]
            assert (await hybrid.search(query, 1, None, "tied"))[0].chunk_id == tied
            assert (await hybrid.search(query, 1, None, "DNS"))[0].chunk_id == second
            ordered = PgChunkRepository(db, 3, 100, lexical_weight=0.5, order_by_distance=True)
            assert [r.chunk_id for r in await hybrid.search(query, 2, None, "DNS")] == [second, near]
            assert [r.chunk_id for r in await ordered.search(query, 2, None, "DNS")] == [near, second]
            assert (await hybrid.search(query, 1, None, "zero"))[0].chunk_id == near
            assert (await repo.search(query, 1, None, "DNS"))[0].chunk_id == near

            # Simulate the application's restricted article view for both rankings.
            await db.execute("ALTER TABLE articles RENAME TO all_articles")
            await db.execute("CREATE VIEW articles AS SELECT * FROM all_articles WHERE title <> 'second'")
            for backend in (repo, hybrid):
                found = await backend.search(query, 10, None, "DNS")
                assert [chunk.chunk_id for chunk in found] == [near, tied, far]
            await db.execute("DROP VIEW articles")
            await db.execute("ALTER TABLE all_articles RENAME TO articles")

            await db.execute("DELETE FROM articles WHERE id = $1", near_article)
            found = await repo.search(query, 10, None)
            assert [chunk.chunk_id for chunk in found] == [tied, second, far]
            found = await hybrid.search(query, 10, None, "near")
            assert [chunk.chunk_id for chunk in found] == [tied, second, far]
            assert not await db.fetchval("SELECT EXISTS (SELECT 1 FROM chunks WHERE id = $1)", near)
        finally:
            await transaction.rollback()
            await db.close()

    asyncio.run(run())
