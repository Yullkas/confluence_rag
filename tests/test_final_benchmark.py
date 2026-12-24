import json

import pytest

from experiments.lora.final_judge import blind, request, validate
from experiments.lora.final_report import metrics, paired
from experiments.lora.final_run import messages

POSITIVE = dict(id="a", kind="single", question="Предел?", required=["15"],
                answer="15 [chunk:1].", passages=[dict(chunk_id=1, title="Профиль", text="До 15.")])
NEGATIVE = dict(POSITIVE, id="b", kind="negative", question="Сколько стоит?", answer="NO_EVIDENCE")


def answer(text, case_id="a"):
    return dict(id=case_id, prediction=text, model="hidden", truncated=False, latency_ms=300, tokens=6)


def test_separate_candidate_and_judge_inputs(monkeypatch, tmp_path):
    monkeypatch.setattr("experiments.lora.final_run.DATA", tmp_path)
    (tmp_path/"history.txt").write_text("history instructions", "utf8")
    row = dict(POSITIVE, history=[{"question": "Какая тема?", "answer": "Квота"}])
    prompt = messages(row)
    data = json.loads(prompt[1]["content"])
    assert set(data) == {"question", "history", "passages"}
    assert data["history"] == row["history"]
    judge = request("gemma", blind(row, answer("15")))
    rubric_data = json.loads(judge["messages"][1]["content"])
    assert rubric_data["reference"] == row["answer"]
    assert rubric_data["candidate"] == "15"
    assert rubric_data["history"] == row["history"]
    assert "hidden" not in str(judge)


def test_judging_counts_and_protocol_are_separate():
    verdicts = [dict(groundedness=2, correctness=2, citations=2, completeness=2),
                dict(groundedness=None, correctness=2, citations=None, completeness=2)]
    result, _ = metrics([POSITIVE, NEGATIVE],
                        [answer("Пятнадцать [chunk:1]."), answer("Сведений нет.", "b")], verdicts)
    assert result["automatic"]["passed"] == 0
    assert result["automatic"]["citations"] == 1
    assert result["judge"]["groundedness"]["n"] == 1
    assert result["judge"]["correctness_all"]["full"] == 2
    assert result["combined"] == 1


def test_false_refusal_cannot_improve_combined_result():
    verdict = dict(groundedness=None, correctness=0, citations=None, completeness=0, reason="Отказ")
    result, _ = metrics([POSITIVE], [answer("NO_EVIDENCE")], [validate(verdict)])
    assert result["raw"]["false_refusal"] == 1
    assert result["judge"]["groundedness"]["mean"] is None
    assert result["combined"] == 0
    with pytest.raises(ValueError):
        validate(dict(verdict, correctness=True))
    with pytest.raises(ValueError):
        validate(dict(verdict, completeness=3))


def test_paired_uses_case_ids():
    assert paired({"a": 2, "b": 0, "c": 2}, {"b": 1, "a": 0, "c": 2}) == {
        "wins": ["a"], "losses": ["b"], "ties": 1}


def test_review_does_not_transfer_scores_to_changed_answers():
    from experiments.lora.final_review import reviewed
    from experiments.lora.final_run import digest

    item = answer("NO_EVIDENCE", "b")
    key = digest(blind(NEGATIVE, item))
    review = {"cases": {"b": {key: "r"}}, "codes": {"r": "2--2 Нет данных."}}
    _, verdict = reviewed(review, NEGATIVE, item)
    assert verdict["correctness"] == verdict["completeness"] == 2
    assert verdict["groundedness"] is verdict["citations"] is None
    with pytest.raises(ValueError, match="Unreviewed"):
        reviewed(review, NEGATIVE, answer("15", "b"))


def test_recorded_judge_checks_refusals_and_quota_boundaries():
    from experiments.lora.final_review import load_review, quota, reviewed
    from experiments.lora.final_run import digest

    saved = load_review()
    assert len(saved["cases"]) == 72
    assert sum(map(len, saved["cases"].values())) == 355
    assert saved["codes"]["r"].startswith("2--2 ")
    assert saved["codes"]["false"].startswith("0--0 ")
    for value, relation in [(14, "<"), (15, "="), (16, ">")]:
        row = dict(POSITIVE, kind="numeric", question=f"В плане одновременно {value} пакетов.",
                   required=["Да" if value <= 15 else "Нет", "15"])
        assert quota(row) == (value, relation, 15)
    item = answer("Да, предел 15 [chunk:1].")
    review = {"cases": {"a": {digest(blind(row, item)): "yes"}}, "codes": saved["codes"]}
    _, verdict = reviewed(review, row, item)
    assert verdict["correctness"] == 0
    assert "16 > 15" in verdict["reason"]


def test_report_reuses_one_verdict_for_identical_answers(monkeypatch, tmp_path):
    from experiments.lora import final_report
    from experiments.lora.final_judge import load_answer
    from experiments.lora.final_run import MODELS, digest, payload, read, write

    monkeypatch.setattr("experiments.lora.final_run.DATA", tmp_path)
    monkeypatch.setattr(final_report, "dataset", lambda: [POSITIVE])
    (tmp_path/"system.txt").write_text("Answer from passages", "utf8")
    (tmp_path/"gemma").mkdir()
    names = ["v2", "base4"]
    for name in names:
        item = answer(POSITIVE["answer"])
        item.update(model=MODELS[name][1], request_sha256=digest(payload(name, POSITIVE)))
        write(tmp_path/f"{name}-a.json", item)
    key = digest(request("gemma", blind(POSITIVE, load_answer(tmp_path, POSITIVE, "v2"))))
    write(tmp_path/"gemma"/f"{key}.json", dict(reason="OK", correctness=2, groundedness=2,
                                               citations=2, completeness=2))
    result = final_report.report(tmp_path, names, "gemma")
    assert result["unique_verdicts"] == 1
    assert result["v2_vs"]["base4"]["strict"]["ties"] == 1
    checks = read(tmp_path/"checks.json")
    assert checks["v2"] == checks["base4"]
    assert checks["v2"][0]["correctness"] == 2
    separate = tmp_path / "reports" / "gemma"
    (tmp_path/"checks.json").write_text("unchanged", encoding="utf8")
    final_report.report(tmp_path, names, "gemma", destination=separate)
    assert read(separate/"checks.json") == checks
    assert (tmp_path/"checks.json").read_text("utf8") == "unchanged"


def test_judges_share_rubric_and_schema_but_have_separate_cache_keys():
    from experiments.lora.final_run import digest

    data = blind(POSITIVE, answer("15"))
    requests = [request(judge, data) for judge in ("gemma", "gemma27", "qwen8")]
    assert len({digest(body) for body in requests}) == 3
    for key in ("messages", "structured_outputs", "temperature", "max_tokens"):
        assert all(body[key] == requests[0][key] for body in requests)
    assert requests[2]["chat_template_kwargs"]["enable_thinking"] is False


def test_agreement_counts_opposites_and_missing_scores_separately():
    from experiments.lora.compare_judges import agreement

    pairs = [(2, 0), (0, 2), (1, 2), (None, None), (0, None), (2, 2)]
    assert agreement(iter(pairs)) == dict(n=6, equal=2, opposite=2, one_null=1, both_null=1)
