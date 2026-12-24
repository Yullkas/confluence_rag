"""Прогон размеченных вопросов через локальный POST /api/v1/chat."""

import argparse
import asyncio
import json
import logging
import secrets
from pathlib import Path
from uuid import uuid4

from pydantic import SecretStr

from app.config import Settings
from scripts.evaluate_rag import load_cases
from scripts.evaluation_io import report_path, write_report
from scripts.load_test import local_api
from scripts.rouge import macro_average
from .api_run import Observations, submit, summarize


def report(dataset: Path, run: Path) -> dict:
    """Проверить полноту прогона и пересчитать метрики без вызовов моделей."""
    cases = load_cases(dataset)
    records = [json.loads(line) for line in run.read_text(encoding="utf-8").splitlines()]
    if len(records) != len(cases):
        raise ValueError("Число ответов не совпадает с размером набора")
    settings = records[0]["settings"]
    rows = []
    for case, record in zip(cases, records, strict=True):
        row = record["result"]
        if (record["settings"] != settings or record["case"] != case.model_dump()
                or row["id"] != case.id or row["gold"] != sorted(case.expected_chunk_ids)):
            raise ValueError(f"Несовместимые данные прогона для {case.id}")
        if row["status"] == 200 and (not row.get("answer") or row["model"] != settings["generation_model"]):
            raise ValueError(f"Отсутствует ответ или изменилась модель для {case.id}")
        row["rouge"] = case.rouge(row["answer"]) if row["status"] == 200 else None
        rows.append(row)
    summary = summarize(rows)
    summary["rouge"] = macro_average(row["rouge"] for row in rows)
    return {"settings": settings, "summary": summary, "results": rows}


async def collect(dataset: Path, output: Path) -> int:
    cases = load_cases(dataset)
    key = secrets.token_urlsafe(32)
    config = Settings(
        chat_api_keys={f"eval-{uuid4().hex}": SecretStr(key)},
        chat_history_ttl=90, chat_user_rpm=300, chat_ip_rpm=300,
    )
    settings = config.model_dump(include={
        "generation_model", "embedding_model", "top_k", "max_cosine_distance", "max_chunk_chars",
        "search_mode", "hybrid_weight", "hybrid_context_order", "max_prompt_tokens", "max_answer_tokens",
        "generation_enable_thinking", "request_timeout",
    })
    metrics = Observations()
    logging.basicConfig(level=logging.INFO, handlers=[metrics])
    rows = []
    async with local_api(config, on_context=metrics.context) as client:
        with output.open("x", encoding="utf-8") as file:
            for case in cases:
                item = {"id": case.id, "gold": sorted(case.expected_chunk_ids), "question": case.question}
                row = await submit(client, metrics, item, key)
                rows.append(row)
                record = {"settings": settings, "case": case.model_dump(), "result": row}
                print(json.dumps(record, ensure_ascii=False), file=file, flush=True)
                print(f"{len(rows)}/{len(cases)} HTTP {row['status']}", flush=True)
    print(report(dataset, output)["summary"])
    return int(any(row["status"] != 200 for row in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--score", type=Path, help="пересчитать сохранённый JSONL без запросов к чату")
    parser.add_argument("--output", type=report_path, required=True, help="новый JSONL прогона или JSON с оценками")
    args = parser.parse_args()
    if args.score:
        result = report(args.dataset, args.score)
        write_report(parser, args.output, result)
        print(result["summary"])
        raise SystemExit(0)
    raise SystemExit(asyncio.run(collect(args.dataset, args.output)))
