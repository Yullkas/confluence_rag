"""Collect ranked contexts for private, labelled prompts with the chat search backend."""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path

import asyncpg

from app.clients.embeddings import VllmEmbeddings
from app.clients.http import model_client
from app.config import Settings
from app.repositories.chunks import PgChunkRepository
from app.vectors import normalize_embedding, vector_literal


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_lines(path):
    with path.open(encoding="utf-8-sig") as file:
        for line in file:
            yield json.loads(line)


async def install_articles(conn, articles, embeddings, dimension):
    """Use session-local tables only. No connection is held while embedding documents."""
    await conn.execute("""
        CREATE TEMP TABLE articles (id bigint PRIMARY KEY, title text, url text);
        CREATE TEMP TABLE chunks (id bigint PRIMARY KEY, article_id bigint,
                                  chunk_text text, embedding vector(4096));
    """)
    await conn.executemany("INSERT INTO pg_temp.articles VALUES ($1,$2,'')",
                           [(a["article_id"], a["title"]) for a in articles])
    await conn.executemany("INSERT INTO pg_temp.chunks VALUES ($1,$2,$3,$4::text::vector)", [
        (a["id"], a["article_id"], a["chunk_text"], vector_literal(normalize_embedding(e, dimension)))
        for a, e in zip(articles, embeddings, strict=True)
    ])


async def collect(root, synthetic=False):
    settings = Settings()
    if settings.embedding_base_url.host not in ("127.0.0.1", "localhost", "::1", "[::1]"):
        raise ValueError("Use a local embedding server")
    source = json.loads((root / "source.json").read_text("utf8"))
    queries = list(dict.fromkeys(r.get("query") or r["question"] for r in read_lines(root / "labels.jsonl")))
    meta = dict(snapshot=digest(source), model=settings.embedding_model,
                dimension=settings.embedding_dimension, instruction=settings.embedding_query_instruction,
                top_k=settings.top_k, max_distance=settings.max_cosine_distance,
                max_chars=settings.max_chunk_chars, synthetic=synthetic)
    manifest = root / "search.json"
    if manifest.exists() and json.loads(manifest.read_text("utf8")) != meta:
        raise ValueError("Search inputs changed, use a fresh directory")
    manifest.write_text(json.dumps(meta, ensure_ascii=False, indent=2), "utf8")
    cache = root / "ranked.jsonl"
    seen = {r["key"] for r in read_lines(cache)} if cache.exists() else set()
    todo = [q for q in queries if digest(q) not in seen]
    timeout = settings.embedding_timeout
    async with model_client(str(settings.embedding_base_url), settings.embedding_api_key, timeout) as client:
        embed = VllmEmbeddings(client, settings.embedding_model, settings.embedding_query_instruction, timeout)
        docs = VllmEmbeddings(client, settings.embedding_model, "", timeout)
        vectors = [await docs.embed_query(a["chunk_text"]) for a in source.values()] if synthetic else []

        async def init(conn):
            if synthetic:
                await install_articles(conn, list(source.values()), vectors, settings.embedding_dimension)
            rows = await conn.fetch("SELECT c.id, c.article_id, a.title, c.chunk_text "
                                    "FROM chunks c JOIN articles a ON a.id=c.article_id")
            if {str(r["id"]): dict(r) for r in rows} != source:
                raise ValueError("Source snapshot does not match PostgreSQL")

        async with asyncpg.create_pool(str(settings.database_url), min_size=1, max_size=1,
                                       init=init, timeout=10, command_timeout=settings.db_timeout) as pool:
            repo = PgChunkRepository(pool, settings.db_timeout, settings.max_chunk_chars)
            with cache.open("a", encoding="utf8") as file:
                for i, query in enumerate(todo, 1):
                    vector = normalize_embedding(await embed.embed_query(query), settings.embedding_dimension)
                    chunks = await repo.search(vector, settings.top_k, settings.max_cosine_distance)
                    for c in chunks:
                        a = source[str(c.chunk_id)]
                        if (c.article_id, c.title, c.text) != (
                            a["article_id"], a["title"], a["chunk_text"][:settings.max_chunk_chars]
                        ):
                            raise ValueError("Index changed during retrieval")
                    result = {"key": digest(query), "hits": [[c.chunk_id, c.cosine_distance] for c in chunks]}
                    file.write(json.dumps(result) + "\n")
                    file.flush()
                    if i % 100 == 0 or i == len(todo):
                        print(root.name, i, "/", len(todo), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    asyncio.run(collect(args.root, args.synthetic))
