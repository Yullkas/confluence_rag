"""HTTP-прогон через отдельный Uvicorn на loopback с настоящими зависимостями чата."""

import argparse
import asyncio
import json
import logging
import random
import secrets
import socket
from collections import Counter, defaultdict
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from functools import partial
from itertools import product
from math import ceil
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import httpx
import uvicorn
from pydantic import SecretStr

from app.config import Settings
from app.main import create_app
from scripts.evaluate_rag import Case, load_cases


class Timings(logging.Handler):
    def __init__(self):
        super().__init__()
        self.data = defaultdict(dict)

    def emit(self, record):
        if not record.name.startswith("app."):
            return
        event = json.loads(record.getMessage())
        if event["event"] not in {"chat_completed", "model_slot_acquired", "generation_completion"}:
            return
        row = self.data[event.get("request_id")]
        if event["event"] == "chat_completed":
            row.update({k: v for k, v in event.items() if k.endswith("_ms") or k in (
                "outcome", "generation_attempts", "context_chunks", "context_prompt_tokens",
            )})
        elif event["event"] == "model_slot_acquired":
            row["slot_wait_ms"] = row.get("slot_wait_ms", 0) + event["wait_ms"]
        elif event["event"] == "generation_completion":
            row["output_tokens"] = row.get("output_tokens", 0) + (event.get("completion_tokens") or 0)


@asynccontextmanager
async def local_api(config: Settings, *, on_context=None, configure_service=None):
    app = create_app(config)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, access_log=False, proxy_headers=False, log_config=None))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            while not server.started:
                if task.done():
                    await task
                    raise RuntimeError("API не запустился")
                await asyncio.sleep(0.02)
            url = f"http://127.0.0.1:{sock.getsockname()[1]}"
            if configure_service is not None:
                configure_service(app.state.chat_service)
            if on_context is not None:
                # Only this isolated Uvicorn instance observes the selected chunk IDs.
                service = app.state.chat_service
                service.answer = partial(service.answer, on_context=on_context)
            async with httpx.AsyncClient(base_url=url, trust_env=False, timeout=config.request_timeout + 5) as client:
                ready = await client.get("/health/ready")
                if ready.status_code != 200:
                    raise RuntimeError(f"Недоступны зависимости: {ready.json()['checks']}")
                yield client
        finally:
            server.should_exit = True
            await task


def percentile(values, p):
    return sorted(values)[ceil(len(values) * p / 100) - 1] if values else None


def summary(rows, elapsed):
    ok = [r for r in rows if r["status"] == 200]
    return {
        "n": len(rows), "elapsed_s": round(elapsed, 3), "ok": len(ok),
        "with_sources": sum(r["sources"] > 0 for r in ok),
        "errors": dict(Counter(r["error"] for r in rows if r["status"] != 200)),
        "ok_rps": round(len(ok) / elapsed, 4),
        "p95_all_ms": percentile([r["http_ms"] for r in rows], 95),
        **{f"p{p}_ms": percentile([r["http_ms"] for r in ok], p) for p in (50, 95, 99)},
        "queue_p95_ms": percentile([r["queue_wait_ms"] for r in ok], 95),
    }


async def measure(settings: Settings, cases: list[Case], clients: int, warmup: bool, metrics: Timings):
    # Каждое первое сообщение принадлежит отдельному пользователю, в том числе прогрев.
    keys = [secrets.token_urlsafe(32) for _ in range(len(cases) + 1)]
    owners = {f"load-{uuid4().hex}": SecretStr(key) for key in keys}
    config = settings.model_copy(update={"chat_api_keys": owners, "chat_history_ttl": 60})
    rows, cleanup = [], []
    async with local_api(config) as client:
        async def submit(index):
            case = cases[index]
            key = keys[index]
            headers = {"Authorization": f"Bearer {key}"}
            start = perf_counter()
            try:
                response = await client.post("/api/v1/chat", json={"message": case.question}, headers=headers)
            except httpx.TimeoutException:
                return {"index": index, "status": 0, "error": "client_timeout",
                        "http_ms": round((perf_counter() - start) * 1000, 2)}
            duration = round((perf_counter() - start) * 1000, 2)
            data = response.json()
            if data.get("chat_id"):
                cleanup.append((headers, data["chat_id"]))
            return {
                "index": index, "status": response.status_code, "http_ms": duration,
                "error": data.get("detail", {}).get("code"), "sources": len(data.get("sources", [])),
                **metrics.data.pop(response.headers["x-request-id"], {}),
            }

        pending = iter(range(len(cases)))

        async def worker():
            for index in pending:
                rows.append(await submit(index))

        try:
            if warmup:
                warm = await submit(-1)
                print("warmup", warm["status"], warm["http_ms"], flush=True)
            started_at = datetime.now(timezone.utc).isoformat()
            start = perf_counter()
            await asyncio.gather(*(worker() for _ in range(clients)))
            elapsed = perf_counter() - start
        finally:
            for headers, chat_id in cleanup:
                deleted = await client.delete(f"/api/v1/chat/{chat_id}", headers=headers)
                deleted.raise_for_status()
    return {"started_at": started_at, "summary": summary(rows, elapsed),
            "requests": sorted(rows, key=lambda row: row["index"])}


async def run(args: argparse.Namespace):
    metrics = Timings()
    logging.basicConfig(level=logging.INFO, handlers=[metrics])
    cases = [case for case in load_cases(args.dataset) if case.expected_chunk_ids]
    random.Random(args.seed).shuffle(cases)
    if args.offset < 0 or args.count < 1 or args.offset + args.count > len(cases):
        raise ValueError("Недостаточно вопросов с ожидаемыми источниками")
    cases = cases[args.offset:args.offset + args.count]
    config = Settings()
    fields = {
        "embedding_model", "generation_model", "top_k", "max_cosine_distance", "max_chunk_chars",
        "max_prompt_tokens", "max_answer_tokens", "request_timeout", "generation_timeout",
        "chat_max_concurrent", "gpu_max_concurrent", "generation_max_concurrent",
        "embedding_max_concurrent", "chat_queue_size", "chat_queue_timeout", "chat_ip_rpm", "chat_user_rpm",
    }
    with args.output.open("x", encoding="utf-8") as output:
        queues = args.queues or [config.chat_queue_size]
        for i, (active, queue) in enumerate(product(args.active, queues)):
            clients = args.clients or active
            test = config.model_copy(update={"chat_max_concurrent": active, "chat_queue_size": queue})
            print(f"active={active} clients={clients} gpu={test.gpu_max_concurrent} queue={queue}", flush=True)
            result = await measure(test, cases, clients, i == 0, metrics)
            result.update(settings=test.model_dump(include=fields), clients=clients, seed=args.seed, offset=args.offset)
            print(json.dumps(result["summary"]), flush=True)
            print(json.dumps(result), file=output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--active", type=int, nargs="+", choices=range(1, 9), required=True)
    parser.add_argument("--clients", type=int, choices=range(1, 21))
    parser.add_argument("--queues", type=int, nargs="+", choices=range(21))
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--offset", type=int, default=0, help="Сколько вопросов пропустить после перемешивания")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
