"""Сравнивает TOP_K и MAX_CHUNK_CHARS на фиксированном наборе вопросов."""

import argparse
import asyncio
from dataclasses import asdict, dataclass
from itertools import product
from math import ceil
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from pydantic import Field, PositiveInt, TypeAdapter, ValidationError, field_validator, model_validator

from app.config import ChunkCharLimit, NonEmpty, Settings, TopK
from app.errors import DependencyError
from app.runtime import open_chat_services
from app.services.chat import CITATION, NO_ANSWER, OUT_OF_SCOPE_ANSWER, ChatService
from app.telemetry import elapsed_ms
from scripts.evaluation_io import QuestionInput, load_dataset, report_path, validation_message, write_report
from scripts.rouge import Scores, macro_average, score_answer


class Question(QuestionInput, extra="forbid"):
    expected_chunk_ids: list[PositiveInt] | None = None
    required_phrases: list[NonEmpty] = Field(default_factory=list)
    reference_answer: NonEmpty | None = None

    @field_validator("expected_chunk_ids")
    @classmethod
    def unique_chunk_ids(cls, values: list[int] | None) -> list[int] | None:
        if values is not None and len(set(values)) != len(values):
            raise ValueError("идентификаторы фрагментов должны быть уникальными")
        return values

    @model_validator(mode="after")
    def check_required_phrases(self) -> "Question":
        if self.expected_chunk_ids == [] and self.required_phrases:
            raise ValueError("у вопроса без ожидаемых фрагментов не должно быть required_phrases")
        return self


class Case(Question):
    expected_chunk_ids: list[PositiveInt]

    def rouge(self, answer: str | None) -> Scores | None:
        return score_answer(self.reference_answer, answer) if self.expected_chunk_ids else None


@dataclass(frozen=True)
class Trial:
    case_id: str
    repeat: int
    request_id: str
    latency_ms: float
    context_chunk_ids: list[int]
    cited_chunk_ids: list[int]
    answer: str | None
    required_phrases_passed: bool | None
    error_code: str | None
    rouge: Scores | None


def load_cases(path: Path) -> list[Case]:
    return load_dataset(path, Case)


def normalized(text: str) -> str:
    return " ".join(text.casefold().split())


async def run_trial(service: ChatService, case: Case, repeat: int) -> Trial:
    context_ids: list[int] = []
    request_id = uuid4().hex
    started = perf_counter()
    try:
        result = await service.answer(case.question, request_id, on_context=context_ids.extend)
    except DependencyError as exc:
        latency_ms = elapsed_ms(started)
        answer, cited_ids, error_code = None, [], exc.code
    else:
        latency_ms = elapsed_ms(started)
        answer, cited_ids, error_code = result.answer, [chunk.chunk_id for chunk in result.sources], None

    phrases_passed = None
    if case.required_phrases:
        answer_text = normalized(CITATION.sub(" ", answer or ""))
        phrases_passed = answer not in {None, NO_ANSWER, OUT_OF_SCOPE_ANSWER} and all(
            normalized(phrase) in answer_text for phrase in case.required_phrases
        )
    return Trial(case.id, repeat, request_id, latency_ms, context_ids, cited_ids, answer,
                 phrases_passed, error_code, case.rouge(answer))


def average(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarize(trials: list[Trial], cases: list[Case]) -> dict:
    expected = {case.id: set(case.expected_chunk_ids) for case in cases}
    context_recall = []
    citation_hits = []
    abstentions = []
    phrase_checks = []
    for trial in trials:
        chunk_ids = expected[trial.case_id]
        if chunk_ids:
            context_recall.append(len(chunk_ids.intersection(trial.context_chunk_ids)) / len(chunk_ids))
            citation_hits.append(bool(chunk_ids.intersection(trial.cited_chunk_ids)))
        else:
            abstentions.append(trial.answer == NO_ANSWER)
        if trial.required_phrases_passed is not None:
            phrase_checks.append(trial.required_phrases_passed)

    latencies = sorted(trial.latency_ms for trial in trials)
    return {
        "attempts": len(trials),
        "errors": sum(trial.error_code is not None for trial in trials),
        "p95_ms": latencies[ceil(0.95 * len(latencies)) - 1],
        "answerable_attempts": len(context_recall),
        "context_hit_rate": average([recall > 0 for recall in context_recall]),
        "context_recall": average(context_recall),
        "citation_hit_rate": average(citation_hits),
        "phrase_check_attempts": len(phrase_checks),
        "required_phrases_pass_rate": average(phrase_checks),
        "unanswerable_attempts": len(abstentions),
        "correct_abstention_rate": average(abstentions),
        "rouge": macro_average(trial.rouge for trial in trials),
    }


async def evaluate(
    settings: Settings, cases: list[Case], variants: list[tuple[int, int]], repeats: int,
) -> list[dict]:
    trials: dict[tuple[int, int], list[Trial]] = {variant: [] for variant in variants}
    async with open_chat_services(settings) as create_service:
        services = {variant: create_service(*variant) for variant in variants}
        for index, (repeat, case) in enumerate(product(range(1, repeats + 1), cases)):
            offset = index % len(variants)
            for variant in variants[offset:] + variants[:offset]:
                trials[variant].append(await run_trial(services[variant], case, repeat))

    return [
        {
            "top_k": top_k,
            "max_chunk_chars": max_chunk_chars,
            "summary": summarize(variant_trials, cases),
            "trials": [asdict(trial) for trial in variant_trials],
        }
        for (top_k, max_chunk_chars), variant_trials in trials.items()
    ]


def percent(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def print_summary(results: list[dict]) -> None:
    print("| TOP_K | MAX_CHUNK_CHARS | Попадание в контекст | Полнота контекста | "
          "Попадание в цитаты | Фразы | Корректные отказы | ROUGE N | ROUGE-1 F1 | ROUGE-2 F1 | "
          "ROUGE-L F1 | Ошибки | p95, мс |")
    print("|" + " --- |" * 13)
    for result in results:
        summary = result["summary"]
        rates = " | ".join(percent(summary[key]) for key in (
            "context_hit_rate", "context_recall", "citation_hit_rate",
            "required_phrases_pass_rate", "correct_abstention_rate",
        ))
        rouge = summary["rouge"]
        f1 = " | ".join(percent(rouge[name]["f1"]) for name in ("rouge1", "rouge2", "rougeL"))
        print(f"| {result['top_k']} | {result['max_chunk_chars']} | {rates} | {rouge['attempts']} | {f1} | "
              f"{summary['errors']}/{summary['attempts']} | {summary['p95_ms']:.1f} |")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="JSON-файл с вопросами")
    parser.add_argument("--top-k", type=int, nargs="+", default=[4, 6, 10], help="значения TOP_K, по умолчанию 4 6 10")
    parser.add_argument("--max-chunk-chars", type=int, nargs="+", default=[5000, 8000],
                        help="значения MAX_CHUNK_CHARS, по умолчанию 5000 8000")
    parser.add_argument("--repeats", type=int, default=1, help="число прогонов каждого вопроса, по умолчанию 1")
    parser.add_argument("--output", type=report_path, help="путь к новому JSON-отчёту с деталями и ответами")
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats должен быть больше нуля")
    try:
        top_k = TypeAdapter(list[TopK]).validate_python(args.top_k)
        chunk_limits = TypeAdapter(list[ChunkCharLimit]).validate_python(args.max_chunk_chars)
        cases = load_cases(args.dataset)
        settings = Settings()
    except ValidationError as exc:
        parser.error(validation_message(exc))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    variants = list(product(dict.fromkeys(top_k), dict.fromkeys(chunk_limits)))
    results = asyncio.run(evaluate(settings, cases, variants, args.repeats))
    print_summary(results)
    if args.output is not None:
        report = {
            "settings": settings.model_dump(include={
                "search_mode", "hybrid_weight", "hybrid_context_order",
                "embedding_model", "embedding_dimension", "embedding_query_instruction", "generation_model",
                "generation_enable_thinking", "max_cosine_distance", "max_prompt_tokens", "max_answer_tokens",
                "embedding_timeout", "db_timeout", "tokenize_timeout", "generation_timeout", "request_timeout",
            }),
            "repeats": args.repeats,
            "cases": [case.model_dump() for case in cases],
            "results": results,
        }
        write_report(parser, args.output, report)
    return int(any(result["summary"]["errors"] for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
