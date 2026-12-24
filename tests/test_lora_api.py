import json

import pytest

from experiments.lora.api_report import compare, passed, read_run, write_comparison
from experiments.lora.api_run import MODELS, load_questions, summarize


def row(i, gold, context, sources, outcome, status=200):
    return {"id": f"test-{i}", "gold": gold, "context": context, "sources": sources,
            "outcome": outcome, "status": status, "http_ms": 20, "gold_articles": gold, "articles": sources}


def test_rag_distinguishes_scope_errors_and_refusal():
    rows = [
        row(1, [1], [1, 2], [1], "answered"),
        row(2, [1, 2], [1, 2], [1], "answered"),
        row(3, [1], [], [], "no_relevant_chunks"),
        row(4, [], [1], [], "model_abstained"),
        row(5, [], [], [], "out_of_scope"),
        row(6, [], [2], [], "error", 503),
        row(7, [], [2], [2], "answered"),
    ]
    assert [r["id"] for r in rows if passed(r)] == ["test-1", "test-4"]
    result = summarize(rows)
    assert result["http_ok"] == 6
    assert result["exact"] == result["correct_refusals"] == 1
    assert result["hit"] == result["context_full"] == 2
    assert result["negative_answers"] == result["false_refusals"] == 1


def test_common_context_requires_identical_order_and_gold():
    baseline = [
        row(1, [1], [1, 2], [2], "answered"),
        row(2, [1], [2, 1], [1], "answered"),
        row(3, [1], [2], [], "model_abstained"),
    ]
    adapted = [
        row(1, [1], [1, 2], [1], "answered"),
        row(2, [1], [1, 2], [2], "answered"),
        baseline[-1],
    ]
    compared = compare({"base4": baseline, "epoch-1": adapted, "base8": baseline})
    paired = compared["test"]["paired"]
    assert paired["same_context_with_all_gold"] == 1
    assert paired["exact_on_common"] == {"base4": 0, "epoch-1": 1, "base8": 0}
    assert paired["fixed"] == ["test-1"] and paired["lost"] == ["test-2"]


def test_incomplete_run_not_reported(tmp_path):
    for split in ("validation", "test"):
        data = {"id": f"{split}-001", "question": "Q", "answer": "A [chunk:1]",
                "passages": [{"chunk_id": 1}], "articles": [2]}
        (tmp_path / f"{split}.jsonl").write_text(json.dumps(data), "utf8")
    _, hashes = load_questions(tmp_path)
    meta = {"sha256": hashes, "settings": {"generation_model": MODELS["base4"][1]}}
    (tmp_path / "base4.json").write_text(json.dumps(meta), "utf8")
    (tmp_path / "base4.jsonl").write_text("", "utf8")
    with pytest.raises(ValueError, match="incomplete"):
        read_run(tmp_path, tmp_path)


def test_epoch_three_pairs_include_each_baseline_and_require_shared_context():
    a = row(1, [1], [1, 2], [1], "answered")
    b = row(2, [1], [1, 2], [1], "answered")
    runs = {
        "base4": [a, b],
        "epoch-1": [dict(a, sources=[2]), b],
        "epoch-3": [a, dict(b, context=[2, 1], sources=[2])],
        "base8": [a, dict(b, sources=[2])],
    }
    results = compare(runs)["test"]["paired"]
    assert results["same_context_with_all_gold"] == 1
    assert results["exact_on_common"] == {"base4": 1, "epoch-1": 0, "epoch-3": 1, "base8": 1}
    assert results["epoch3_vs"] == {
        "base4": {"fixed": [], "lost": ["test-2"]},
        "epoch-1": {"fixed": ["test-1"], "lost": ["test-2"]},
        "base8": {"fixed": [], "lost": []},
    }


def test_legacy_and_four_model_runs_are_separate(tmp_path):
    rows = []
    for split in ("validation", "test"):
        case = {"id": f"{split}-001", "question": "Q | text", "answer": "A [chunk:1]",
                "passages": [{"chunk_id": 1}], "articles": [2]}
        (tmp_path / f"{split}.jsonl").write_text(json.dumps(case), "utf8")
        rows.append(dict(row(1, [1], [1], [1], "answered"), id=case["id"], answer="A [chunk:1]"))
    _, hashes = load_questions(tmp_path)
    for variant, (_, name) in MODELS.items():
        meta = {"sha256": hashes, "settings": {"generation_model": name}}
        (tmp_path / f"{variant}.json").write_text(json.dumps(meta), "utf8")
        lines = [json.dumps(dict(r, model=name, request_id=variant + r["id"])) for r in rows]
        (tmp_path / f"{variant}.jsonl").write_text("\n".join(lines), "utf8")
    legacy, _ = read_run(tmp_path, tmp_path, legacy=True)
    assert set(legacy) == {"base4", "epoch-1", "base8"}
    full, _ = read_run(tmp_path, tmp_path)
    assert set(full) == {*legacy, "epoch-3"}
    write_comparison(tmp_path, tmp_path, full)
    report = (tmp_path / "comparison.md").read_text("utf8")
    assert report.count("| epoch-3 | да |") == 2
    assert "Q &#124; text" in report
