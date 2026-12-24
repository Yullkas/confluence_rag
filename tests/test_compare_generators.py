import asyncio
import json
from contextlib import asynccontextmanager

import httpx
import pytest

from app.config import Settings
from app.errors import DependencyTimeout, DependencyUnavailable
from app.repositories.chunks import Chunk
from app.services.chat import ChatService, NO_ANSWER
from scripts import compare_generators as benchmark
from scripts.generation_metrics import GenerationCase, QuestionResult, Run, judge_metrics, summarize
from scripts.judge_rag import ComparisonEvaluation


FIRST = Chunk(42, 1, "Отпуск", "", "Заявление через HR-портал.")
SECOND = Chunk(43, 2, "Контакты", "", "Телефон отдела кадров.")


class Retrieval:
    def __init__(self):
        self.queries = []
        self.searches = 0

    async def embed_query(self, query):
        self.queries.append(query)
        if query == "Сбой?":
            raise DependencyTimeout("embedding_timeout")
        return [0, 1] if query == "Пусто?" else [1, 0]

    async def search(self, vector, top_k, max_distance, query):
        self.searches += 1
        return [] if vector[0] == 0 else [FIRST, SECOND]


def service(retrieval):
    return ChatService(
        retrieval, retrieval, None, scope_description="Тест", dimension=2, top_k=2,
        max_cosine_distance=None, max_prompt_tokens=256, request_timeout=1,
    )


@pytest.fixture
def settings():
    return Settings(
        _env_file=None, database_url="postgresql://user:placeholder@127.0.0.1/test",
        chat_api_keys={"reader": "placeholder-api-key-for-tests"}, max_prompt_tokens=256,
    )


def completion(text):
    return httpx.Response(200, json={"choices": [{"message": {"content": text}, "finish_reason": "stop"}]})


def verdict(data):
    refused = data["answer"] == NO_ANSWER
    reason = {"reason": "Проверено", "fragment_ids": []}
    scores = {name: {"score": 2, **reason} for name in (
        "relevance", "groundedness", "completeness", "abstention", "citation_support", "correctness",
    )}
    if refused:
        scores["groundedness"]["score"] = scores["citation_support"]["score"] = None
    else:
        scores["citation_support"]["fragment_ids"] = [42]
    if "reference_answer" not in data:
        scores["correctness"]["score"] = None
    return {
        "answerability": {"status": "insufficient" if refused else "full", **reason},
        "scores": scores,
        "claim_issues": [],
    }


def test_comparison_uses_one_search_and_identical_prompts_and_pairs_scores(tmp_path, monkeypatch, capsys, settings):
    dataset = tmp_path / "questions.json"
    cases = [
        {"id": "1", "question": "Где?", "expected_chunk_ids": [42], "required_phrases": ["hr-портал"],
         "reference_answer": "На портале HR."},
        {"id": "2", "question": "Сколько?", "expected_chunk_ids": []},
        {"id": "3", "question": "У кого?", "expected_article_ids": [1]},
        {"id": "4", "question": "Сбой?", "expected_chunk_ids": [42]},
        {"id": "5", "question": "Пусто?", "expected_chunk_ids": []},
        {"id": "6", "question": "Слишком длинно?", "expected_chunk_ids": [42]},
    ]
    dataset.write_text(json.dumps(cases), encoding="utf-8")
    output = tmp_path / "report.json"
    retrieval = Retrieval()
    prompts, judged = [], []

    @asynccontextmanager
    async def open_services(config):
        yield lambda top_k, max_chunk_chars: service(retrieval)

    def provider(request):
        payload = json.loads(request.content)
        model = payload["model"]
        data = json.loads(payload["messages"][1]["content"])
        question = data["question"]
        if model == "judge":
            assert set(data) <= {"question", "answer", "fragments", "reference_answer"}
            assert request.headers["Authorization"] == "Bearer judge-secret"
            assert data["fragments"] == [{"id": 42, "title": FIRST.title, "text": FIRST.text}]
            judged.append(data)
            response = verdict(data)
            if question == "У кого?" and len(judged) == 6:
                response["scores"]["citation_support"]["fragment_ids"] = [43]
            return completion(json.dumps(response))

        assert "reference_answer" not in data
        assert request.headers.get("Authorization") == ("Bearer one-secret" if model == "one" else None)
        if request.url.path == "/tokenize":
            too_long = question == "Слишком длинно?" or (model == "two" and len(data["passages"]) > 1)
            return httpx.Response(200, json={"count": 257 if too_long else 200})
        assert [p["chunk_id"] for p in data["passages"]] == [42]
        prompts.append((model, payload["messages"]))
        return completion("NO_EVIDENCE" if question == "Сколько?" else "HR-портал [chunk:42]")

    monkeypatch.setattr(benchmark, "Settings", lambda: settings)
    monkeypatch.setattr(benchmark, "open_chat_services", open_services)
    monkeypatch.setattr(benchmark, "model_client", lambda url, key, timeout: httpx.AsyncClient(
        base_url=url, transport=httpx.MockTransport(provider),
        headers={"Authorization": f"Bearer {key.get_secret_value()}"} if key else {},
    ))
    monkeypatch.setenv("CANDIDATE_1_API_KEY", "one-secret")
    monkeypatch.delenv("CANDIDATE_2_API_KEY", raising=False)
    monkeypatch.setenv("JUDGE_API_KEY", "judge-secret")
    status = benchmark.main([
        str(dataset), "--candidate", "one", "http://one", "--candidate", "two", "http://two",
        "--judge-model", "judge", "--judge-base-url", "http://judge", "--output", str(output),
    ])
    assert status == 1
    assert retrieval.queries == [case["question"] for case in cases]
    assert retrieval.searches == 5
    assert [name for name, _ in prompts] == ["one", "two", "two", "one", "one", "two"]
    assert all(prompts[i][1] == prompts[i + 1][1] for i in range(0, 6, 2))
    assert judged[0]["reference_answer"] == "На портале HR."
    text = output.read_text(encoding="utf-8")
    stdout = capsys.readouterr().out
    for private in (FIRST.text, "postgresql://", "judge-secret", "one-secret", "placeholder-api-key"):
        assert private not in text + stdout
    assert "HR-портал" not in stdout
    report = json.loads(text)
    assert report["skipped"] == 2 and report["preparation_errors"] == 1
    rows = report["results"]
    assert rows[2]["runs"]["two"]["judge_error"] == "judge_invalid_fragment_ids"
    assert rows[3]["preparation_error"] == "embedding_timeout"
    assert rows[4]["skipped"] == "no_relevant_chunks"
    assert rows[5]["skipped"] == "context_over_budget"
    for stats in report["summary"].values():
        assert stats["attempts"] == 3
        assert stats["judge"]["paired_cases"] == 2
        scores = stats["judge"]["scores"]
        assert scores["groundedness"] == scores["correctness"] == {"mean": 2, "full_rate": 1, "n": 1}
        assert scores["relevance"]["n"] == 2
        assert stats["required_phrases_pass_rate"] == stats["correct_abstention_rate"] == 1
        assert stats["citation_hit_rate"] == stats["article_hit_rate"] == 1
        assert stats["citation_cases"] == stats["article_cases"] == 1
        assert stats["false_abstention_rate"] == 0


def test_comparison_without_judge_keeps_errors_and_excludes_missing_gold(settings):
    class Candidate:
        async def count_tokens(self, messages):
            return 100

        async def generate(self, messages):
            question = json.loads(messages[1]["content"])["question"]
            if question == "Ошибка?":
                return "Ответ [chunk:999]"
            if question == "Тайм-аут?":
                raise DependencyTimeout("generation_timeout")
            return "NO_EVIDENCE"

    cases = [GenerationCase(id=str(i), question=q, expected_chunk_ids=ids) for i, (q, ids) in enumerate([
        ("Ошибка?", [42]), ("Тайм-аут?", []), ("Отказ?", [43]), ("Пропуск?", [44]),
    ])]
    rows = asyncio.run(benchmark.compare(service(Retrieval()), settings, cases, {"model": Candidate()}))
    stats = summarize(rows, "model")
    assert stats["attempts"] == 4 and stats["generation_errors"] == 2
    assert stats["invalid_citations"] == 1
    assert stats["answerable_cases"] == 2 and stats["false_abstention_rate"] == 0.5
    assert stats["unanswerable_cases"] == 1 and stats["correct_abstention_rate"] == 0
    assert stats["judge"]["paired_cases"] == 0
    assert stats["p95_ms"] == max(row.runs["model"].latency_ms for row in rows[2:])
    assert summarize(rows[:2], "model")["p95_ms"] is None


def test_claim_metrics_count_answers_once_and_ignore_nonfactual_refusals():
    refused = verdict({"answer": NO_ANSWER})
    valid = verdict({"answer": "Через портал [chunk:42]"})
    wrong = verdict({"answer": "По телефону [chunk:42]"})
    wrong["scores"]["groundedness"]["score"] = 0
    wrong["scores"]["citation_support"]["score"] = 0
    wrong["claim_issues"] = [
        {"claim": "По телефону", "status": "contradicted", "fragment_ids": [42]},
        {"claim": "До пятницы", "status": "unsupported", "fragment_ids": []},
    ]
    stats = judge_metrics([ComparisonEvaluation.model_validate(v) for v in (refused, valid, wrong)])
    assert stats["paired_cases"] == 3 and stats["factual_answers"] == 2
    assert stats["claim_issue_rate"] == stats["contradiction_rate"] == 0.5
    assert stats["scores"]["citation_support"] == {"mean": 1, "full_rate": 0.5, "n": 2}
    assert stats["scores"]["correctness"] == {"mean": None, "full_rate": None, "n": 0}


def test_partial_article_hit_and_missing_retrieval_are_distinct():
    case = GenerationCase(id="multi", question="Какие условия?", expected_article_ids=[1, 2])
    run = Run(request_id="r", latency_ms=10, attempts=1, answer="Ответ [chunk:42]", cited_article_ids=[1])
    complete = QuestionResult(case=case, context_article_ids=[1, 2], runs={"model": run})
    incomplete = QuestionResult(case=case, context_article_ids=[1], runs={"model": run})
    stats = summarize([complete, incomplete], "model")
    assert stats["article_cases"] == 1
    assert stats["article_hit_rate"] == 1
    assert stats["all_articles_hit_rate"] == 0


def test_missing_labels_are_distinct_from_explicit_no_answer_and_retry_is_counted(settings):
    class Candidate:
        calls = 0

        async def count_tokens(self, messages):
            return 100

        async def generate(self, messages):
            self.calls += 1
            if self.calls == 1:
                raise DependencyUnavailable("generation_output_limit")
            return "NO_EVIDENCE"

    cases = [GenerationCase(id="unknown", question="Где?"),
             GenerationCase(id="no", question="Как?", expected_chunk_ids=[])]
    rows = asyncio.run(benchmark.compare(service(Retrieval()), settings, cases, {"model": Candidate()}))
    stats = summarize(rows, "model")
    assert stats["attempts"] == 2 and stats["retries"] == 1
    assert stats["correct_abstention_rate"] == 1 and stats["unanswerable_cases"] == 1
    assert stats["false_abstention_rate"] is None
