"""Evaluate deployed generators on the sealed retrieval-v2 split, without chat fallbacks."""
import argparse
import asyncio
import hashlib
import json
from collections import Counter
from contextlib import AsyncExitStack
from pathlib import Path
from time import perf_counter

from app.clients.http import model_available, model_client, post_json
from .quality import words

DATA = Path(".local/lora-v2/frozen/data")
OUT = Path(".local/benchmarks/final72")
MODELS = {
    "v2": (8002, "Qwen3-4B-LoRA-retrieval-v2"),
    "base4": (8002, "Qwen/Qwen3-4B-Instruct-2507"),
    "epoch-1": (8002, "Qwen3-4B-LoRA-epoch-1"),
    "epoch-3": (8002, "Qwen3-4B-LoRA-epoch-3"),
    "base8": (8003, "Qwen/Qwen3-8B-FP8"),
    "ministral": (18084, "mistralai/Ministral-3-8B-Instruct-2512"),
}
TEST_SHA = "90263502b23660f57d0c01da1e01ef79392bbf3691a3e004f4293ba8125f447b"


def read(path):
    return json.loads(path.read_text("utf8"))


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", "utf8")
    tmp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest()


def dataset():
    if hashlib.sha256((DATA / "test.jsonl").read_bytes()).hexdigest() != TEST_SHA:
        raise ValueError("Unexpected test split")
    manifest = read(DATA.parents[1] / "run/manifest.json")
    for name, sha in manifest["sha256"].items():
        if hashlib.sha256((DATA / name).read_bytes()).hexdigest() != sha:
            raise ValueError(name)
    rows = [json.loads(line) for line in (DATA / "test.jsonl").read_text("utf8").splitlines()]
    kinds = ("single", "multi", "hard", "numeric", "negative", "history")
    if (len({r["id"] for r in rows}) != 72
            or len({digest([r["question"], r.get("history")]) for r in rows}) != 72
            or Counter(r["kind"] for r in rows) != dict.fromkeys(kinds, 12)):
        raise ValueError("Wrong cases")
    questions = {words(r["question"]) for r in rows}
    passages = {words(p["text"]) for r in rows for p in r["passages"]}
    for path in [DATA/"train.jsonl", DATA/"validation.jsonl", Path(".local/lora/data/train.jsonl")]:
        prior = [json.loads(line) for line in path.read_text("utf8").splitlines()]
        if questions.intersection(words(r["question"]) for r in prior):
            raise ValueError(f"{path} overlap question")
        if passages.intersection(words(p["text"]) for r in prior for p in r["passages"]):
            raise ValueError(f"{path} overlap text")
    return rows


def messages(row):
    fields = ("question", "passages", "history") if row.get("history") else ("question", "passages")
    body = json.dumps({k: row[k] for k in fields}, ensure_ascii=False)
    system = (DATA / ("history.txt" if row.get("history") else "system.txt")).read_text("utf8")
    return [{"role": "system", "content": system},
            {"role": "user", "content": body.replace("<", "\\u003c").replace(">", "\\u003e")}]


def payload(name, row):
    body = dict(model=MODELS[name][1], messages=messages(row), temperature=0, max_tokens=256)
    if name == "base8":
        body["chat_template_kwargs"] = {"enable_thinking": False}
    return body


async def generate(out, names):
    rows = dataset()
    out.mkdir(exist_ok=True, parents=True)
    async with AsyncExitStack() as stack:
        clients = {}
        for name in names:
            port, model = MODELS[name]
            client = await stack.enter_async_context(model_client(f"http://127.0.0.1:{port}", None, 45))
            if not await model_available(client, model):
                raise ValueError(model)
            clients[name] = client
            await post_json(client, "/v1/chat/completions",
                            dict(model=model, messages=[dict(role="user", content="Ответь ОК.")],
                                 max_tokens=8, temperature=0), 45, "warmup")
        for i, row in enumerate(rows):
            j = i % len(names)
            for name in names[j:] + names[:j]:
                path = out / f"{name}-{row['id']}.json"
                body = payload(name, row)
                if path.exists():
                    if read(path)["request_sha256"] != digest(body):
                        raise ValueError(path)
                    continue
                start = perf_counter()
                raw = await post_json(clients[name], "/v1/chat/completions", body, 45, "generation")
                ms = round(1000 * (perf_counter() - start), 2)
                choice = raw["choices"][0]
                if raw["model"] != body["model"] or choice["finish_reason"] not in ("stop", "length"):
                    raise ValueError((raw["model"], choice["finish_reason"]))
                write(path, dict(id=row["id"], model=raw["model"], request_sha256=digest(body),
                                 prediction=choice["message"]["content"] or "",
                                 truncated=choice["finish_reason"] == "length",
                                 latency_ms=ms, tokens=raw["usage"]["completion_tokens"]))
            if i % 6 == 5 or i == 0:
                print(i+1, names, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("names", nargs="+", choices=MODELS)
    args = parser.parse_args()
    asyncio.run(generate(args.out, args.names))
