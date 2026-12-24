import json

import pytest

from app.services.prompts import NO_ANSWER, NO_EVIDENCE, OUT_OF_SCOPE_ANSWER
from experiments.lora.chat_benchmark import report
from experiments.lora.compare_rouge import compare
from scripts.evaluate_rag import Case
from scripts.rouge import macro_average, score_answer


def test_rouge_handles_cyrillic_numbers_repetition_and_citations():
    scores = score_answer("Ещё 3 дня [chunk:15].", "ЕЩЕ 3 дня, дня! [chunk:987]")
    assert scores["rouge1"] == scores["rougeL"] == {"precision": 3/4, "recall": 1, "f1": 6/7}
    assert scores["rouge2"] == {"precision": 2/3, "recall": 1, "f1": 4/5}
    assert score_answer("3 дня", "5 дней")["rouge1"]["f1"] == 0


def test_order_and_noncontiguous_subsequence():
    scores = score_answer("один два три", "три два один")
    assert scores["rouge1"]["f1"] == 1
    assert scores["rouge2"]["f1"] == 0
    assert scores["rougeL"]["f1"] == 1/3
    assert score_answer("один три", "один два три")["rougeL"]["f1"] == 4/5
    assert score_answer("да", "да")["rouge2"]["f1"] == 0


@pytest.mark.parametrize("answer", [NO_ANSWER, NO_EVIDENCE, OUT_OF_SCOPE_ANSWER, ""])
def test_false_refusals_are_zero_even_when_words_overlap(answer):
    scores = score_answer("В базе знаний есть сведения.", answer)
    assert all(value == 0 for group in scores.values() for value in group.values())


def test_missing_pairs_and_macro_average():
    assert score_answer(None, "ответ") is None
    assert score_answer("[chunk:1]", "ответ") is None
    assert score_answer("эталон", None) is None
    assert macro_average([None])["rougeL"]["recall"] is None
    summary = macro_average([score_answer("а б", "а"), None, score_answer("а", "а б")])
    assert summary["attempts"] == 2
    assert summary["rouge1"] == {"precision": 0.75, "recall": 0.75, "f1": 2/3}


def test_http_report_checks_pairs_and_separates_expected_refusals(tmp_path):
    dataset, log = tmp_path / "questions.json", tmp_path / "run.jsonl"
    records = []
    for i, (gold, answer, outcome) in enumerate([
        ([1], "Пять дней [chunk:1]", "answered"),
        ([2], NO_ANSWER, "no_relevant_chunks"),
        ([], NO_ANSWER, "model_abstained"),
        ([3], None, "error"),
    ]):
        case = Case(id=str(i), question=f"Сколько {i}?", expected_chunk_ids=gold,
                    reference_answer="Пять дней" if gold else None)
        row = dict(id=case.id, gold=gold, status=200 if answer else 503, answer=answer,
                   model="test", outcome=outcome, http_ms=10, sources=[1] if i == 0 else [])
        records.append(dict(settings={"generation_model": "test"}, case=case.model_dump(), result=row))
    dataset.write_text(json.dumps([r["case"] for r in records]), encoding="utf-8")
    log.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
    summary = report(dataset, log)["summary"]
    assert summary["rouge"]["attempts"] == 2
    assert summary["rouge"]["rougeL"]["f1"] == 0.5
    assert summary["correct_refusals"] == summary["false_refusals"] == 1
    assert summary["http_ok"] == 3
    log.write_text("\n".join(map(json.dumps, records[::-1])), encoding="utf-8")
    with pytest.raises(ValueError, match="Несовместимые"):
        report(dataset, log)
    log.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="Число ответов"):
        report(dataset, log)


def test_comparison_uses_common_pairs_and_checks_settings(tmp_path):
    dataset = tmp_path / "questions.json"
    cases = [Case(id=str(i), question=f"Сколько {i}?", expected_chunk_ids=[1, 2],
                  reference_answer="Пять дней").model_dump() for i in range(3)]
    dataset.write_text(json.dumps(cases), encoding="utf-8")

    def run(model, answers, top_k=4):
        log = tmp_path / f"{model}.jsonl"
        records = []
        for case, answer in zip(cases, answers, strict=True):
            context = [2, 1] if model == "lora" and case["id"] == "1" else [1, 2]
            row = dict(id=case["id"], gold=[1, 2], status=200 if answer else 503, answer=answer,
                       model=model, http_ms=10, sources=[], context=context)
            settings = dict(generation_model=model, top_k=top_k)
            records.append(dict(settings=settings, case=case, result=row))
        log.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
        return log

    base = run("base", [NO_ANSWER, "Пять дней", "Пять дней"])
    lora = run("lora", ["Пять дней", "Пять дней", None])
    results = compare(dataset, base, lora)
    assert results["paired_cases"] == 2
    assert results["excluded_answerable_ids"] == ["2"]
    assert results["changed_context_ids"] == ["1"]
    for metric in results["paired_rouge"].values():
        assert metric["delta_pp"]["f1"] == 50
        assert (metric["higher_f1"], metric["equal_f1"], metric["lower_f1"]) == (1, 1, 0)
    with pytest.raises(ValueError, match="настройки"):
        compare(dataset, base, run("other", [NO_ANSWER] * 3, top_k=6))
