"""Compare deployed models through real HTTP requests to isolated Uvicorn instances."""
import argparse
import asyncio
import hashlib
import json
import logging
import secrets
from collections import Counter
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from pydantic import SecretStr

from app.api.chat import ChatResponse
from app.config import Settings
from app.services.chat import CITATION, NO_ANSWER, OUT_OF_SCOPE_ANSWER
from app.telemetry import request_id_var
from scripts.load_test import Timings, local_api, percentile

MODELS = {
    "base4": (8002, "Qwen/Qwen3-4B-Instruct-2507"),
    "epoch-1": (8002, "Qwen3-4B-LoRA-epoch-1"),
    "epoch-3": (8002, "Qwen3-4B-LoRA-epoch-3"),
    "base8": (8003, "Qwen/Qwen3-8B-FP8"),
}


class Observations(Timings):
    def measure_stream(self, service):
        from .streaming import TimedGeneration
        service.generation = TimedGeneration(service.generation, self)

    def context(self, ids):
        self.data[request_id_var.get()]["context"] = list(ids)

    def emit(self, record):
        super().emit(record)
        if record.name == "app.services.chat":
            event = json.loads(record.getMessage())
            if event["event"] == "chat_completed":
                self.data[event["request_id"]]["model"] = event["generation_model"]


def load_questions(folder):
    cases, digests = [], {}
    for split in ("validation", "test"):
        data = (folder / f"{split}.jsonl").read_bytes()
        digests[split] = hashlib.sha256(data).hexdigest()
        for line in data.decode().splitlines():
            row = json.loads(line)
            gold = sorted(set(map(int, CITATION.findall(row["answer"]))))
            if bool(gold) == (row["answer"] == "NO_EVIDENCE") or not row["id"].startswith(split + "-"):
                raise ValueError(f"Bad reference: {row['id']}")
            cases.append({"id": row["id"], "question": row["question"], "gold": gold})
    if len({c["id"] for c in cases}) != len(cases) or not cases:
        raise ValueError("Duplicate or missing cases")
    return cases, digests


async def submit(client, metrics, case, key):
    headers = {"Authorization": f"Bearer {key}"}
    started = perf_counter()
    response = await client.post("/api/v1/chat", json={"message": case["question"]}, headers=headers)
    duration = round((perf_counter() - started) * 1000, 2)
    rid = response.headers["x-request-id"]
    record = dict(id=case["id"], gold=case["gold"], status=response.status_code,
                  request_id=rid, http_ms=duration, sources=[], **metrics.data.pop(rid, {}))
    if "first_text_at" in record:
        record["rag_ttft_ms"] = round((record.pop("first_text_at") - started) * 1000, 3)
    if response.status_code != 200:
        record["error"] = response.json()["detail"]["code"]
        return record
    body = ChatResponse.model_validate(response.json())
    try:
        by_id = {s.chunk_id: s.article_id for s in body.sources}
        cited = set(map(int, CITATION.findall(body.answer)))
        if cited != by_id.keys() or not cited.issubset(record.get("context", [])):
            raise ValueError(f"Invalid sources for {case['id']}")
        if (body.answer == NO_ANSWER) != (record["outcome"] in {
            "model_abstained", "no_relevant_chunks", "context_over_budget",
        }) or (body.answer == OUT_OF_SCOPE_ANSWER) != (record["outcome"] == "out_of_scope"):
            raise ValueError(f"Inconsistent API result: {case['id']}")
        record.update(sources=sorted(cited), articles=sorted(set(by_id.values())), answer=body.answer)
        record["history"] = body.chat_id is not None
        return record
    finally:
        if body.chat_id is not None:
            deleted = await client.delete(f"/api/v1/chat/{body.chat_id}", headers=headers)
            deleted.raise_for_status()


def summarize(rows):
    positive = [r for r in rows if r["gold"]]
    negative = [r for r in rows if not r["gold"]]
    completed = [r for r in rows if r["status"] == 200]
    return dict(
        n=len(rows), http_ok=len(completed), positive=len(positive), negative=len(negative),
        outcomes=dict(Counter(r.get("error", r.get("outcome")) for r in rows)),
        context_full=sum(set(r["gold"]) <= set(r.get("context", [])) for r in positive),
        context_any=sum(bool(set(r["gold"]) & set(r.get("context", []))) for r in positive),
        exact=sum(r["status"] == 200 and r["sources"] == r["gold"] for r in positive),
        hit=sum(bool(set(r["sources"]) & set(r["gold"])) for r in positive),
        false_refusals=sum(r["status"] == 200 and not r["sources"] for r in positive),
        correct_refusals=sum(r.get("outcome") in {"model_abstained", "no_relevant_chunks"} for r in negative),
        negative_answers=sum(bool(r["sources"]) for r in negative),
        p50_ms=percentile([r["http_ms"] for r in completed], 50),
        p95_ms=percentile([r["http_ms"] for r in completed], 95),
    )


async def run(args):
    metrics = Observations()
    logging.basicConfig(level=logging.INFO, handlers=[metrics])
    cases, hashes = load_questions(args.data)
    args.out.mkdir(exist_ok=True, parents=True)
    for variant in args.variants:
        port, model = MODELS[variant]
        key = secrets.token_urlsafe(32)
        settings = Settings(
            generation_model=model, generation_base_url=f"http://127.0.0.1:{port}",
            chat_api_keys={f"eval-{uuid4().hex}": SecretStr(key)},
            chat_history_ttl=90, chat_user_rpm=300, chat_ip_rpm=300,
        )
        fields = {"embedding_model", "generation_model", "top_k", "max_cosine_distance", "max_chunk_chars",
                  "search_mode", "hybrid_weight", "hybrid_context_order",
                  "max_prompt_tokens", "max_answer_tokens", "request_timeout", "generation_timeout"}
        meta = {"sha256": hashes, "settings": settings.model_dump(include=fields)}
        file = args.out / f"{variant}.jsonl"
        if file.exists():
            raise FileExistsError(file)
        if args.ttft:
            meta["stream_generation"] = True
        async with local_api(settings, on_context=metrics.context,
                             configure_service=metrics.measure_stream if args.ttft else None) as client:
            warm = await submit(client, metrics, {"id": "warm", "gold": [], "question":
                "Как проверить применение доменной политики на рабочей станции?"}, key)
            print("warm", model, warm.get("outcome"), warm.get("error"), flush=True)
            if warm.get("model") != model or warm["status"] != 200:
                raise RuntimeError("Warmup failed")
            meta["warmup_ms"] = warm["http_ms"]
            if args.smoke:
                continue
            (args.out / f"{variant}.json").write_text(json.dumps(meta, indent=2), "utf8")
            rows = []
            with file.open("x", encoding="utf8") as output:
                for case in cases:
                    row = await submit(client, metrics, case, key)
                    if row.get("model") != model:
                        raise ValueError(f"Unexpected model for {case['id']}")
                    print(json.dumps(row, ensure_ascii=False), file=output, flush=True)
                    rows.append(row)
                    if len(rows) % 8 == 0 or len(rows) == len(cases):
                        print(variant, len(rows), summarize(rows)["outcomes"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(".local/lora/data"))
    parser.add_argument("--out", type=Path, default=Path(".local/lora/api-four"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--ttft", action="store_true", help="Stream vLLM answer inside the benchmark API")
    parser.add_argument("variants", choices=MODELS, nargs="+")
    asyncio.run(run(parser.parse_args()))
