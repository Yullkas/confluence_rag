"""Считает метрики генераторов на общих вопросах и отделяет ошибки от отказов."""

from math import ceil
from statistics import median

from pydantic import BaseModel, Field, PositiveInt, model_validator

from app.services.chat import CITATION, NO_ANSWER
from scripts.evaluate_rag import Question, average, normalized
from scripts.judge_rag import ComparisonEvaluation


class GenerationCase(Question):
    expected_article_ids: list[PositiveInt] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_labels(self) -> "GenerationCase":
        if self.expected_chunk_ids == [] and (self.expected_article_ids or self.reference_answer):
            raise ValueError("для вопроса без ответа не задавайте статьи или эталонный ответ")
        return self


class Run(BaseModel):
    request_id: str
    latency_ms: float
    attempts: int
    answer: str | None = None
    cited_chunk_ids: list[int] = Field(default_factory=list)
    cited_article_ids: list[int] = Field(default_factory=list)
    generation_error: str | None = None
    judge_error: str | None = None
    evaluation: ComparisonEvaluation | None = None


class QuestionResult(BaseModel):
    case: GenerationCase
    context_chunk_ids: list[int] = Field(default_factory=list)
    context_article_ids: list[int] = Field(default_factory=list)
    skipped: str | None = None
    preparation_error: str | None = None
    runs: dict[str, Run] = Field(default_factory=dict)

    @property
    def can_check_answer(self) -> bool:
        expected = self.case.expected_chunk_ids
        return (
            (expected is None or (bool(expected) and set(expected).issubset(self.context_chunk_ids)))
            and set(self.case.expected_article_ids).issubset(self.context_article_ids)
        )


def judge_metrics(verdicts: list[ComparisonEvaluation]) -> dict:
    scores = {}
    for key in ("groundedness", "citation_support", "correctness", "completeness", "relevance", "abstention"):
        values = [getattr(v.scores, key).score for v in verdicts]
        applicable = [value for value in values if value is not None]
        scores[key] = {"n": len(applicable), "mean": average(applicable),
                       "full_rate": average([value == 2 for value in applicable])}
    factual = [v for v in verdicts if v.scores.groundedness.score is not None or v.claim_issues]
    return {
        "paired_cases": len(verdicts),
        "factual_answers": len(factual),
        "scores": scores,
        "claim_issue_rate": average([bool(v.claim_issues) for v in factual]),
        "contradiction_rate": average([any(i.status == "contradicted" for i in v.claim_issues) for v in factual]),
    }


def summarize(results: list[QuestionResult], model: str) -> dict:
    runs = [row.runs[model] for row in results if row.runs]
    successful = [run for run in runs if run.generation_error is None]
    latencies = sorted(run.latency_ms for run in successful)
    citations, articles, all_articles = [], [], []
    refusals, false_refusals, phrases, verdicts = [], [], [], []
    for row in results:
        if not row.runs:
            continue
        run = row.runs[model]
        if all(candidate.evaluation is not None for candidate in row.runs.values()):
            verdicts.append(run.evaluation)

        case = row.case
        if case.expected_chunk_ids == []:
            refusals.append(run.answer == NO_ANSWER)
            continue
        # Не приписываем генератору пропуски эталонных фрагментов при поиске.
        if not row.can_check_answer:
            continue
        if case.expected_chunk_ids or case.expected_article_ids:
            false_refusals.append(run.answer == NO_ANSWER)
        if case.expected_article_ids:
            expected = set(case.expected_article_ids)
            articles.append(bool(expected.intersection(run.cited_article_ids)))
            all_articles.append(expected.issubset(run.cited_article_ids))
        if case.expected_chunk_ids:
            citations.append(bool(set(case.expected_chunk_ids).intersection(run.cited_chunk_ids)))
        if case.required_phrases:
            text = normalized(CITATION.sub(" ", run.answer or ""))
            phrases.append(run.answer not in (None, NO_ANSWER) and all(
                normalized(phrase) in text for phrase in case.required_phrases
            ))

    return {
        "attempts": len(runs),
        "generation_errors": len(runs) - len(successful),
        "invalid_citations": sum(run.generation_error == "generation_invalid_citations" for run in runs),
        "judge_errors": sum(run.judge_error is not None for run in runs),
        "retries": sum(run.attempts > 1 for run in runs),
        "p50_ms": median(latencies) if latencies else None,
        "p95_ms": latencies[ceil(0.95 * len(latencies)) - 1] if latencies else None,
        "answerable_cases": len(false_refusals),
        "article_cases": len(articles),
        "article_hit_rate": average(articles),
        "all_articles_hit_rate": average(all_articles),
        "citation_cases": len(citations),
        "citation_hit_rate": average(citations),
        "false_abstention_rate": average(false_refusals),
        "phrase_cases": len(phrases),
        "required_phrases_pass_rate": average(phrases),
        "unanswerable_cases": len(refusals),
        "correct_abstention_rate": average(refusals),
        "judge": judge_metrics(verdicts),
    }
