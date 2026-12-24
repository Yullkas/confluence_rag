"""Сравнивает генераторы на одних и тех же фрагментах Confluence."""

import argparse
import asyncio
import os
from contextlib import AsyncExitStack
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import httpx
from pydantic import ValidationError

from app.clients.generation import VllmGeneration
from app.clients.http import model_client
from app.config import Settings
from app.errors import DependencyError
from app.repositories.chunks import Chunk
from app.runtime import open_chat_services
from app.services.chat import ChatService, Generation, fit_context, generate_answer
from app.telemetry import elapsed_ms, request_id_var
from scripts.evaluate_rag import percent
from scripts.evaluation_io import load_dataset, report_path, validation_message, write_report
from scripts.generation_metrics import GenerationCase, QuestionResult, Run, summarize
from scripts.judge_rag import JudgeSettings, ModelEndpoint, judge_answer


async def prepare(
    service: ChatService, question: str, candidates: dict[str, Generation],
) -> tuple[list[dict[str, str]], list[Chunk]] | None:
    async def largest_prompt(messages: list[dict[str, str]]) -> int:
        return max([await model.count_tokens(messages) for model in candidates.values()])

    chunks = await service.retrieve(question, {})
    if not chunks:
        return None
    messages, selected, _ = await fit_context(
        question, chunks, {"tokenize_calls": 0}, [], largest_prompt, service.max_prompt_tokens,
    )
    return messages, selected


async def run_model(
    model: Generation, question: str, messages: list[dict[str, str]], selected: list[Chunk], settings: Settings,
) -> Run:
    request_id = uuid4().hex
    token = request_id_var.set(request_id)
    metrics = {"tokenize_calls": 0}
    started = perf_counter()
    try:
        result = await asyncio.wait_for(
            generate_answer(model, question, messages, selected, [], settings.max_prompt_tokens, metrics),
            settings.request_timeout,
        )
        return Run(request_id=request_id, latency_ms=elapsed_ms(started), attempts=metrics["generation_attempts"],
                   answer=result.answer, cited_chunk_ids=[chunk.chunk_id for chunk in result.sources],
                   cited_article_ids=list(dict.fromkeys(chunk.article_id for chunk in result.sources)))
    except (DependencyError, asyncio.TimeoutError) as exc:
        code = exc.code if isinstance(exc, DependencyError) else "request_timeout"
        return Run(request_id=request_id, latency_ms=elapsed_ms(started), attempts=metrics.get("generation_attempts", 0),
                   generation_error=code)
    finally:
        request_id_var.reset(token)


async def compare(
    service: ChatService, settings: Settings, cases: list[GenerationCase], candidates: dict[str, Generation],
    judge: tuple[httpx.AsyncClient, JudgeSettings] | None = None,
) -> list[QuestionResult]:
    results = []
    names = list(candidates)
    offset = 0
    for case in cases:
        row = QuestionResult(case=case)
        results.append(row)
        try:
            context = await asyncio.wait_for(
                prepare(service, case.question, candidates), settings.request_timeout,
            )
        except (DependencyError, asyncio.TimeoutError) as exc:
            row.preparation_error = exc.code if isinstance(exc, DependencyError) else "preparation_timeout"
            continue
        if context is None:
            row.skipped = "no_relevant_chunks"
            continue
        messages, selected = context
        if not selected:
            row.skipped = "context_over_budget"
            continue
        row.context_chunk_ids = [chunk.chunk_id for chunk in selected]
        row.context_article_ids = list(dict.fromkeys(chunk.article_id for chunk in selected))
        for name in names[offset:] + names[:offset]:
            row.runs[name] = await run_model(candidates[name], case.question, messages, selected, settings)
        offset = (offset + 1) % len(names)

        if judge is not None:
            client, config = judge
            for run in row.runs.values():
                if run.answer is None:
                    continue
                try:
                    run.evaluation = await judge_answer(
                        client, config, case.question, run.answer, selected,
                        comparison=True, reference_answer=case.reference_answer if row.can_check_answer else None,
                    )
                except DependencyError as exc:
                    run.judge_error = exc.code
    return results


async def evaluate(
    settings: Settings, cases: list[GenerationCase], endpoints: list[ModelEndpoint], judge_config: JudgeSettings | None,
) -> dict:
    async with AsyncExitStack() as stack:
        create_service = await stack.enter_async_context(open_chat_services(settings))
        service = create_service(settings.top_k, settings.max_chunk_chars)
        candidates = {}
        for endpoint in endpoints:
            client = await stack.enter_async_context(model_client(
                str(endpoint.base_url), endpoint.api_key, max(settings.generation_timeout, settings.tokenize_timeout),
            ))
            candidates[endpoint.model] = VllmGeneration(
                client, endpoint.model, settings.tokenize_timeout, settings.generation_timeout,
                settings.max_answer_tokens, settings.generation_enable_thinking,
            )
        judge = None
        if judge_config is not None:
            client = await stack.enter_async_context(model_client(
                str(judge_config.base_url), judge_config.api_key, judge_config.timeout,
            ))
            judge = (client, judge_config)
        results = await compare(service, settings, cases, candidates, judge)

    return {
        "settings": settings.model_dump(include={
            "search_mode", "hybrid_weight", "hybrid_context_order",
            "embedding_model", "top_k", "max_cosine_distance", "max_chunk_chars",
            "max_prompt_tokens", "max_answer_tokens", "request_timeout", "generation_timeout", "tokenize_timeout",
        }),
        "enable_thinking": {name: model.enable_thinking for name, model in candidates.items()},
        "judge_model": judge_config.model if judge_config else None,
        "preparation_errors": sum(row.preparation_error is not None for row in results),
        "skipped": sum(row.skipped is not None for row in results),
        "summary": {name: summarize(results, name) for name in candidates},
        "results": [row.model_dump() for row in results],
    }


def print_summary(report: dict) -> None:
    print(f"Вопросов {len(report['results'])}, пропущено {report['skipped']}, "
          f"ошибок подготовки {report['preparation_errors']}")
    print("| Модель | Ошибки / попытки | Статьи | Фрагменты | Верный отказ | Ложный отказ | p95, мс |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for model, stats in report["summary"].items():
        rates = " | ".join(percent(stats[key]) for key in (
            "article_hit_rate", "citation_hit_rate", "correct_abstention_rate", "false_abstention_rate",
        ))
        latency = stats["p95_ms"]
        p95 = f"{latency:.1f}" if latency is not None else "—"
        print(f"| {model} | {stats['generation_errors']} / {stats['attempts']} | {rates} | {p95} |")
    if report["judge_model"]:
        print("Доля максимальных оценок судьи на общих вопросах (в скобках число оценок)")
        print("| Модель | Факты | Ссылки | Эталон | Полнота | По теме | Отказ | Ошибки судьи |")
        print("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for model, stats in report["summary"].items():
            rates = " | ".join(f"{percent(score['full_rate'])} ({score['n']})"
                               for score in stats["judge"]["scores"].values())
            print(f"| {model} | {rates} | {stats['judge_errors']} |")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="набор scripts.evaluate_rag")
    parser.add_argument("--candidate", nargs=2, action="append", required=True, metavar=("MODEL", "BASE_URL"),
                        help="повторите для каждой модели vLLM")
    parser.add_argument("--judge-model")
    parser.add_argument("--judge-base-url")
    parser.add_argument("--judge-timeout", type=float, default=60)
    parser.add_argument("--judge-max-tokens", type=int, default=2048)
    parser.add_argument("--output", type=report_path, required=True, help="новый JSON-отчёт")
    args = parser.parse_args(argv)
    if (args.judge_model is None) != (args.judge_base_url is None):
        parser.error("--judge-base-url и --judge-model указываются вместе")
    try:
        endpoints = [
            ModelEndpoint(model=name, base_url=url, api_key=os.getenv(f"CANDIDATE_{i}_API_KEY"))
            for i, (name, url) in enumerate(args.candidate, start=1)
        ]
        if len({item.model for item in endpoints}) != len(endpoints):
            parser.error("имена моделей должны быть уникальными")
        judge = None
        if args.judge_model is not None:
            judge = JudgeSettings(
                model=args.judge_model, base_url=args.judge_base_url, api_key=os.getenv("JUDGE_API_KEY"),
                timeout=args.judge_timeout, max_tokens=args.judge_max_tokens,
            )
        cases = load_dataset(args.dataset, GenerationCase)
        settings = Settings()
    except ValidationError as exc:
        parser.error(validation_message(exc))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    report = asyncio.run(evaluate(settings, cases, endpoints, judge))
    write_report(parser, args.output, report)
    print_summary(report)
    return int(report["preparation_errors"] > 0 or any(
        not stats["attempts"] or stats["generation_errors"] or stats["judge_errors"]
        for stats in report["summary"].values()
    ))


if __name__ == "__main__":
    raise SystemExit(main())
