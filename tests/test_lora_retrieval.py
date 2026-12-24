import json
import re
from collections import Counter

import pytest

from app.services.prompts import HISTORY_PROMPT, build_messages
from experiments.lora.dataset import QUOTAS, check_splits, materialize
from experiments.lora.holdout import make
from experiments.lora.quality import choose, complete, validation_metrics


def label(kind):
    source, rows = make("validation")
    return source, next(r for r in rows if r["kind"] == kind)


def test_real_ranked_order_and_missing_evidence():
    source, item = label("multi")
    hits = [[2003, .11], [2002, .15], [2001, .17]]
    row = materialize(item, hits, source, 8000)
    assert row["articles"] == [2003, 2002, 2001]
    assert [p["chunk_id"] for p in row["passages"]] == row["articles"]
    assert row["distances"] == [.11, .15, .17]
    assert materialize(item, hits[:-1], source, 8000) is None
    source["2002"]["article_id"] = 2001
    assert materialize(item, hits, source, 8000) is None
    with pytest.raises(ValueError, match="order"):
        materialize(item, hits[::-1], source, 8000)


def test_no_empty_training_prompts_and_no_missing_distractor():
    source, negative = label("negative")
    assert materialize(negative, [], source, 8000) is None
    assert materialize(negative, [[2001, .3]], source, 8000)["answer"] == "NO_EVIDENCE"
    _, hard = label("hard")
    assert materialize(hard, [[2002, .2]], source, 8000) is None
    assert materialize(hard, [[2002, .2], [2001, .3]], source, 8000)["distractor"] == 2001


def test_history_is_not_resolved_query_or_label():
    source, followup = label("history")
    case = materialize(followup, [[2001, .2]], source, 8000)
    assert case["history"] == followup["history"]
    assert case["question"] != followup["query"]
    assert "query" not in case
    messages = build_messages(case["question"], [], history=case["history"])
    assert HISTORY_PROMPT in messages[0]["content"]
    assert json.loads(messages[1]["content"])["history"] == case["history"]
    with pytest.raises(ValueError):
        materialize(dict(followup, history=[]), [[2001, .2]], source, 8000)


def test_split_checks_include_distractors():
    source, item = label("single")
    row = materialize(item, [[2001, .15], [2003, .2]], source, 8000)
    with pytest.raises(ValueError, match="Duplicate"):
        check_splits({"train": [row, row]})
    with pytest.raises(ValueError, match="leakage"):
        check_splits({"train": [row], "validation": [
            dict(row, question="Другой вопрос", articles=[2003], passages=row["passages"][1:])
        ]})


def test_generated_holdouts_and_perfect_answers():
    assert sum(QUOTAS.values()) == 1000
    splits = {}
    for split, first in [("validation", 2001), ("test", 3001)]:
        source, labels = make(split)
        assert Counter(r["kind"] for r in labels) == {k: 12 for k in QUOTAS}
        rows = []
        answers = []
        for n, item in enumerate(labels):
            a = first + 2 * (n // 12)
            row = materialize(item, [[a, .1], [a+1, .2]], source, 8000)
            rows.append(dict(row, id=n))
            answers.append(dict(id=n, prediction=row["answer"], truncated=False))
        splits[split] = rows
        result = validation_metrics(rows, answers)
        assert result["passed"] == 72
        assert result["refusals"] == 12
        assert result["details"] == 60
        with pytest.raises(ValueError, match="Incomplete"):
            validation_metrics(rows, answers[:-1])
    check_splits(splits)


def test_details_and_bindings_matter_even_with_right_citations():
    source, item = label("multi")
    row = materialize(item, [[2001, .2], [2002, .3]], source, 8000)
    row["id"] = 1
    swapped = "Ветка разработки — 90 сут. [chunk:2001]. Релизная ветка — 5 сут. [chunk:2002]."
    assert not complete(row, swapped)
    assert not complete(row, row["answer"].replace("90", "190"))
    assert not complete(row, row["answer"] + " Ещё 60 суток.")
    assert not complete(row, row["answer"].replace("90", ""))
    bad = validation_metrics([row], [dict(id=1, prediction=swapped, truncated=False)])
    good = validation_metrics([row], [dict(id=1, prediction=row["answer"], truncated=False)])
    assert bad["citations"] == 1 and bad["passed"] == 0
    assert choose({"base4": good, "epoch-1": bad}) == "base4"
    assert choose({"base4": bad, "epoch-1": good, "epoch-2": good}) == "epoch-1"


@pytest.mark.parametrize("split", ["validation", "test"])
def test_holdout_limits_cover_both_sides_and_exact_boundary(split):
    _, labels = make(split)
    offsets = Counter()
    for item in labels:
        if item["kind"] == "numeric":
            value = int(re.search(r"одновременно (\d+)", item["question"])[1])
            limit = int(item["required"][1])
            offsets[value - limit] += 1
            assert item["answer"].startswith("Да" if value <= limit else "Нет")
    assert offsets == {-1: 4, 0: 4, 1: 4}
