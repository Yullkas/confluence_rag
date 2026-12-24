"""ROUGE по словам для ответов чата. Ссылки на источники оцениваются отдельно."""

import re
from collections import Counter
from collections.abc import Iterable
from itertools import pairwise
from statistics import mean

from app.services.prompts import CITATION, NO_ANSWER, NO_EVIDENCE, OUT_OF_SCOPE_ANSWER


Scores = dict[str, dict[str, float]]


def _tokens(text: str) -> list[str]:
    plain = CITATION.sub(" ", text).casefold().replace("ё", "е")
    return re.findall(r"\w+", plain)


def _lcs(a: list[str], b: list[str]) -> int:
    """Длина наибольшей общей подпоследовательности с памятью на одну строку."""
    if len(a) < len(b):
        a, b = b, a
    lengths = [0] * (len(b) + 1)
    for token in a:
        diagonal = 0
        for j, other in enumerate(b, 1):
            previous = lengths[j]
            lengths[j] = diagonal + 1 if token == other else max(lengths[j - 1], previous)
            diagonal = previous
    return lengths[-1]


def _metrics(matches: int, predicted: int, expected: int) -> dict[str, float]:
    return {
        "precision": matches / max(1, predicted),
        "recall": matches / max(1, expected),
        "f1": 2 * matches / max(1, predicted + expected),
    }


def score_answer(reference: str | None, answer: str | None) -> Scores | None:
    """Передавайте эталон только для вопросов, на которые в базе есть ответ."""
    expected = _tokens(reference or "")
    if not expected or answer is None:
        return None
    text = answer.strip()
    predicted = [] if text in {NO_ANSWER, NO_EVIDENCE, OUT_OF_SCOPE_ANSWER} else _tokens(text)
    unigrams = (Counter(predicted) & Counter(expected)).total()
    bigrams = (Counter(pairwise(predicted)) & Counter(pairwise(expected))).total()
    n, m = len(predicted), len(expected)
    return {
        "rouge1": _metrics(unigrams, n, m),
        "rouge2": _metrics(bigrams, max(0, n - 1), m - 1),
        "rougeL": _metrics(_lcs(predicted, expected), n, m),
    }


def macro_average(scores: Iterable[Scores | None]) -> dict:
    rows = [row for row in scores if row is not None]
    return {
        "attempts": len(rows),
        **{
            name: {
                metric: mean(row[name][metric] for row in rows) if rows else None
                for metric in ("precision", "recall", "f1")
            }
            for name in ("rouge1", "rouge2", "rougeL")
        },
    }
