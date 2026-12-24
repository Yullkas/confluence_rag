import json

import pytest

from app.repositories.chunks import Chunk
from app.services.chat import build_messages
from experiments.lora.prepare import build
from experiments.lora.report import paired
from experiments.lora.score import score, summarize


def fixture_data():
    return {str(i): {"article_id": article, "id": i, "title": f"Title {i}", "chunk_text": f"Text {i}"}
            for i, article in enumerate([3, 5, 16, 9, 10, 11, 2, 8, 14], 1)}


def test_grouping_and_gold():
    lines = ["1 2 3|Q1|A [1] B [3]", "4 5 6|Q2", "7 8 9|Q3|C [8]"]
    cases = build(fixture_data(), lines)
    assert cases == build(fixture_data(), lines)
    assert cases["validation"][0]["answer"] == "NO_EVIDENCE"
    row = cases["train"][0]
    assert row["answer"] == "A [chunk:1] B [chunk:3]"
    messages = build_messages("Q1", [Chunk(**p, url="", article_id=a)
                                     for a, p in zip(row["articles"], row["passages"])])
    assert json.loads(messages[1]["content"])["passages"] == row["passages"]


@pytest.mark.parametrize("line", ["1 2 4|Q|A [1]", "1 2 3|Q|A [5]", "1 2 3|Q|A", "1 1 2|Q|A [1]"])
def test_leak_or_invalid_reference(line):
    with pytest.raises(ValueError):
        build(fixture_data(), [line])


def test_duplicates_across_splits():
    data = fixture_data()
    lines = ["1 2 3|Q|A [1]", "4 5 6|Another|A [4]"]
    data["5"]["chunk_text"] = "Text 1"
    with pytest.raises(ValueError, match="leaked"):
        build(data, lines)
    with pytest.raises(ValueError):
        build(fixture_data(), lines + [lines[0]])


def test_scoring_before_fallback():
    case = build(fixture_data(), ["1 2 3|Q|A [1]"])["train"][0]
    assert score(case, "A [chunk:1].")["evidence_ok"]
    assert score(case, "A [chunk:1].")["token_f1"] == 1
    assert not score(case, "A [chunk:1].", True)["evidence_ok"]
    assert not score(case, "[chunk:1]")["evidence_ok"]
    assert score(case, "A [chunk:1] [chunk:2]")["wrong"]
    assert score(case, "A [chunk:100]")["unknown"]
    assert score(case, "A [chunk:1] [chunk: 4]")["malformed"]
    assert score(case, "A")["missing"]
    refused = score(case, "NO_EVIDENCE")
    assert refused["false_refusal"] and refused["citation_error"]
    case["answer"] = "NO_EVIDENCE"
    negative = score(case, "NO_EVIDENCE")
    assert negative["correct_refusal"] and negative["evidence_ok"]
    assert score(case, "A")["unsupported_answer"]
    assert not score(case, "")["evidence_ok"]
    result = summarize([negative, refused])
    assert result["citation_error"] == result["evidence_ok"] == 1


def test_paired_errors():
    assert paired({"a": 1, "b": 1, "c": 0}, {"c": 1, "b": 0, "a": 0}) == (2, 1)
    with pytest.raises(ValueError):
        paired({"a": 1}, {"b": 1})
