"""Tune pgvector cutoffs and optional lexical weights on validation, before generation."""
import argparse
import asyncio
import json
from pathlib import Path

from app.config import Settings
from app.repositories.chunks import PgChunkRepository
from app.runtime import open_chat_services
from app.services.chat import CITATION
from app.vectors import normalize_embedding

LIMITS = (2, 3, 4, 5, 6, 8, 10)
DISTANCES = (0.35, 0.38, 0.40, 0.42, 0.45, 0.50)


def grid(samples):
    results = []
    for k in LIMITS:
        for threshold in DISTANCES:
            complete = hits = sent = negatives = covered = 0
            for gold, neighbors in samples:
                # Only vector order is invariant to trimming by cosine distance.
                selected = [c.chunk_id for c in neighbors if c.cosine_distance <= threshold][:k]
                sent += len(selected)
                if gold:
                    complete += gold.issubset(selected)
                    hits += bool(gold.intersection(selected))
                    covered += len(gold.intersection(selected))
                else:
                    negatives += bool(selected)
            results.append(dict(k=k, threshold=threshold, complete=complete, hits=hits,
                                covered=covered, passages=sent, negatives_with_context=negatives))
    return results


async def weights(path):
    settings = Settings(search_mode="vector")
    async with open_chat_services(settings) as create:
        service = create(settings.top_k, settings.max_chunk_chars)
        candidates = [service.repository] + [
            PgChunkRepository(service.repository.pool, settings.db_timeout, settings.max_chunk_chars,
                              lexical_weight=w) for w in (0.25, 0.5, 1.0, 1.5)
        ]
        results = [dict(weight=repo.lexical_weight, complete=0, covered=0, reciprocal_sum=0.0)
                   for repo in candidates]
        positive = 0
        for line in path.read_text("utf8").splitlines():
            case = json.loads(line)
            gold = set(map(int, CITATION.findall(case["answer"])))
            if not gold:
                continue
            positive += 1
            question = case["question"]
            vector = normalize_embedding(await service.embeddings.embed_query(question), settings.embedding_dimension)
            for repo, result in zip(candidates, results, strict=True):
                hits = await repo.search(vector, settings.top_k, settings.max_cosine_distance, question)
                ranks = [i for i, hit in enumerate(hits, 1) if hit.chunk_id in gold]
                result["complete"] += len(ranks) == len(gold)
                result["covered"] += len(ranks)
                result["reciprocal_sum"] += 1 / ranks[0] if ranks else 0
        for result in results:
            result["mrr"] = round(result.pop("reciprocal_sum") / positive, 5)
        return {"top_k": settings.top_k, "max_distance": settings.max_cosine_distance,
                "positive": positive, "results": results}


async def evaluate(path):
    settings = Settings(search_mode="vector", max_cosine_distance=max(DISTANCES))
    samples = []
    async with open_chat_services(settings) as create:
        service = create(max(LIMITS), settings.max_chunk_chars)
        for line in path.read_text("utf8").splitlines():
            case = json.loads(line)
            gold = set(map(int, CITATION.findall(case["answer"])))
            neighbors = await asyncio.wait_for(service.retrieve(case["question"], {}), settings.request_timeout)
            samples.append((gold, neighbors))
    return {"positive": sum(bool(gold) for gold, _ in samples),
            "negative": sum(not gold for gold, _ in samples), "results": grid(samples)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(".local/lora/data"))
    parser.add_argument("--weights", action="store_true", help="Compare lexical weights at the configured k and cutoff")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run = weights if args.weights else evaluate
    report = asyncio.run(run(args.data / "validation.jsonl"))
    with args.output.open("x", encoding="utf8") as file:
        json.dump(report, file, indent=2)
    for row in report["results"]:
        print(*row.values())
