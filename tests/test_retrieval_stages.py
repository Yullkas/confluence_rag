import json

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.repositories.chunks import Chunk
from experiments.lora.api_run import MODELS, load_questions
from experiments.lora.scope_probe import OUTSIDE
from experiments.lora.search_grid import grid
from experiments.lora.search_report import report


@pytest.mark.parametrize("invalid", [
    {"search_mode": "unsupported"}, {"hybrid_weight": 0}, {"hybrid_weight": 2.01}, {"hybrid_weight": float("nan")},
])
def test_search_settings_reject_invalid_values(invalid):
    with pytest.raises(ValidationError, match=next(iter(invalid))):
        Settings(_env_file=None, database_url="postgresql://test@localhost/test",
                 chat_api_keys={"reader": "test-key-for-confluence-reader"}, **invalid)


def test_search_grid_counts_complete_evidence_and_unanswerable_questions():
    neighbors = [Chunk(i, 1, "", "", "text", d) for i, d in enumerate((0.2, 0.3, 0.42), 1)]
    results = grid([({1, 3}, neighbors), (set(), neighbors[-1:])])
    by_params = {(r["k"], r["threshold"]): r for r in results}
    assert by_params[2, 0.42]["complete"] == 0
    assert by_params[3, 0.40]["negatives_with_context"] == 0
    assert by_params[3, 0.42] == dict(k=3, threshold=0.42, complete=1, hits=1, covered=2,
                                     passages=4, negatives_with_context=1)


def test_stages_match_same_questions_even_if_order_of_sources_changed(tmp_path):
    for split in ("validation", "test"):
        item = {"id": split + "-001", "question": "Q", "answer": "A [chunk:1]"}
        (tmp_path / f"{split}.jsonl").write_text(json.dumps(item), "utf8")
    cases, hashes = load_questions(tmp_path)
    folders = [tmp_path / "before", tmp_path / "after"]
    for index, folder in enumerate(folders):
        folder.mkdir()
        meta = {"sha256": hashes, "settings": {"top_k": 2 + index}, "stream_generation": True}
        (folder / "base4.json").write_text(json.dumps(meta), "utf8")
        routes = [dict(id=f"outside-{n+1}", status=200, outcome="out_of_scope", retrieved=False)
                  for n in range(len(OUTSIDE))]
        (folder / "scope.json").write_text(json.dumps(routes), "utf8")
        rows = [dict(id=c["id"], gold=c["gold"], status=200, request_id=folder.name + c["id"],
                     sources=[2 - index], model=MODELS["base4"][1], context=[2, 1] if index else [1, 2],
                     outcome="answered", answer="A [chunk:1]", ttft_ms=10, rag_ttft_ms=20, http_ms=30)
                for c in cases]
        path = folder / "base4.jsonl"
        path.write_text("\n".join(map(json.dumps, rows)), "utf8")
    result = report(folders, tmp_path)["after"]
    assert result["passed"] == result["same_questions"]["n"] == 2
    assert result["common_answers"]["n"] == 0
    assert result["positive_word_f1"] == 1
    assert result["gained"] == ["test-001", "validation-001"]
    rows[0]["rag_ttft_ms"] = 31
    path.write_text("\n".join(map(json.dumps, rows)), "utf8")
    with pytest.raises(ValueError, match="timing"):
        report(folders, tmp_path)
