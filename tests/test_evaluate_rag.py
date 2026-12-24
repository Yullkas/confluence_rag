import json
from contextlib import asynccontextmanager
from dataclasses import replace

import httpx
import pytest

from app.config import Settings
from app.errors import DependencyUnavailable
from app.repositories.chunks import Chunk
from app.services.chat import NO_ANSWER, ChatService
from scripts import evaluate_rag, judge_rag
from scripts.evaluation_io import QuestionInput, load_dataset


FIRST = Chunk(42, 7, "Отпуск", "https://wiki.example/vacation", "Длинный фрагмент " * 4)
SECOND = Chunk(43, 7, "Отпуск", "https://wiki.example/vacation", "Кратко")


@pytest.mark.parametrize("case_type", [QuestionInput, evaluate_rag.Case])
def test_datasets_reject_duplicate_questions_by_id(tmp_path, case_type):
    dataset = tmp_path / "questions.json"
    case = {"id": "one", "question": "Где?", "expected_chunk_ids": [42]}
    dataset.write_text(json.dumps([case, case]), encoding="utf-8")
    with pytest.raises(ValueError, match="уникальными"):
        load_dataset(dataset, case_type)


def test_judge_accepts_labels_but_evaluation_checks_them(tmp_path):
    dataset = tmp_path / "questions.json"
    case = {"id": "one", "question": "  Где?  ", "expected_chunk_ids": [], "required_phrases": ["HR"]}
    dataset.write_text(json.dumps([case]), encoding="utf-8")
    assert load_dataset(dataset, QuestionInput)[0].question == "Где?"
    with pytest.raises(ValueError, match="required_phrases"):
        evaluate_rag.load_cases(dataset)


def test_evaluation_refuses_existing_report_before_calling_models(tmp_path):
    report = tmp_path / "report.json"
    report.write_text("original", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        evaluate_rag.main(["questions.json", "--output", str(report)])
    assert exc.value.code == 2
    assert report.read_text(encoding="utf-8") == "original"


class Embeddings:
    async def embed_query(self, query):
        return [0, 1] if query == "Без ответа?" else [1, 0]


class Search:
    def __init__(self, max_chunk_chars):
        self.max_chunk_chars = max_chunk_chars

    async def search(self, vector, top_k, max_distance, query):
        if vector[0] == 0:
            return []
        return [replace(chunk, text=chunk.text[:self.max_chunk_chars]) for chunk in (FIRST, SECOND)[:top_k]]


class Generation:
    async def check_scope(self, messages):
        return True

    async def count_tokens(self, messages):
        passages = json.loads(messages[1]["content"])["passages"]
        return 300 + sum(len(passage["text"]) for passage in passages)

    async def generate(self, messages):
        data = json.loads(messages[1]["content"])
        if data["question"] == "Сбой?":
            raise DependencyUnavailable("generation_unavailable")
        return f"Через HR-ПОРТАЛ. [chunk:{data['passages'][-1]['chunk_id']}]"


def test_matrix_measures_actual_context_and_keeps_failed_trials(tmp_path, monkeypatch, capsys):
    cases = [
        {"id": "answer", "question": "Где оформить отпуск?", "expected_chunk_ids": [42],
         "required_phrases": ["hr-портал"], "reference_answer": "Через HR-портал."},
        {"id": "abstention", "question": "Без ответа?", "expected_chunk_ids": [], "reference_answer": NO_ANSWER},
        {"id": "failure", "question": "Сбой?", "expected_chunk_ids": [42, 43], "reference_answer": "Ответ"},
    ]
    dataset = tmp_path / "questions.json"
    dataset.write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8-sig")
    output = tmp_path / "report.json"
    settings = Settings(
        _env_file=None, database_url="postgresql://user:placeholder@127.0.0.1/test",
        chat_api_keys={"reader": "placeholder-api-key-for-tests"},
    )

    @asynccontextmanager
    async def open_services(config):
        assert config is settings

        def create_service(top_k, max_chunk_chars):
            return ChatService(
                Embeddings(), Search(max_chunk_chars), Generation(), dimension=2, top_k=top_k,
                scope_description=config.chat_scope_description,
                max_cosine_distance=None, max_prompt_tokens=310, request_timeout=1,
            )

        yield create_service

    monkeypatch.setattr(evaluate_rag, "open_chat_services", open_services)
    monkeypatch.setattr(evaluate_rag, "Settings", lambda: settings)
    status = evaluate_rag.main([
        str(dataset), "--top-k", "1", "2", "--max-chunk-chars", "5", "50", "--output", str(output),
    ])

    assert status == 1
    assert "p95" in capsys.readouterr().out
    report_text = output.read_text(encoding="utf-8")
    assert "postgresql://" not in report_text
    assert "placeholder-api-key-for-tests" not in report_text
    results = json.loads(report_text)["results"]
    assert [(result["top_k"], result["max_chunk_chars"]) for result in results] == [(1, 5), (1, 50), (2, 5), (2, 50)]
    compact = results[2]
    assert compact["trials"][0]["context_chunk_ids"] == [42, 43]
    assert compact["trials"][0]["cited_chunk_ids"] == [43]
    assert compact["trials"][2]["context_chunk_ids"] == [42, 43]
    assert compact["trials"][2]["error_code"] == "generation_unavailable"
    summary = compact["summary"]
    assert summary["rouge"]["attempts"] == 1
    assert summary["rouge"]["rouge1"]["f1"] == 1
    assert compact["trials"][0]["rouge"]["rouge2"]["recall"] == 1
    assert compact["trials"][1]["rouge"] is compact["trials"][2]["rouge"] is None
    assert results[1]["summary"]["rouge"]["rougeL"]["f1"] == 0
    assert summary["context_hit_rate"] == summary["context_recall"] == 1
    assert summary["citation_hit_rate"] == 0
    assert summary["required_phrases_pass_rate"] == summary["correct_abstention_rate"] == 1
    assert summary["errors"] == 1
    assert summary["p95_ms"] == max(trial["latency_ms"] for trial in compact["trials"])
    assert results[1]["trials"][0]["context_chunk_ids"] == []
    assert results[1]["summary"]["required_phrases_pass_rate"] == 0
    assert results[3]["summary"]["context_hit_rate"] == 0.5
    assert results[3]["summary"]["context_recall"] == 0.25


def test_judge_uses_exact_prompt_context_and_writes_validated_results(tmp_path, monkeypatch):
    questions = ["Где оформить отпуск?", "Сбой?", "Чужой ID?", "Невалидный JSON?", "Без ответа?"]
    dataset = tmp_path / "questions.json"
    dataset.write_text(json.dumps([
        {"id": str(index), "question": question} for index, question in enumerate(questions)
    ], ensure_ascii=False), encoding="utf-8-sig")
    output = tmp_path / "judge-report.json"
    settings = Settings(
        _env_file=None, database_url="postgresql://user:placeholder@127.0.0.1/test",
        chat_api_keys={"reader": "placeholder-api-key-for-tests"}, max_chunk_chars=16,
    )
    generated = {}
    judged = {}

    class SearchWithExtraChunk(Search):
        async def search(self, vector, top_k, max_distance, query):
            chunks = await super().search(vector, top_k, max_distance, query)
            if chunks:
                chunks.append(replace(FIRST, chunk_id=44, text="Вне бюджета"))
            return chunks

    class RecordingGeneration(Generation):
        async def generate(self, messages):
            data = json.loads(messages[1]["content"])
            generated[data["question"]] = data["passages"]
            return await super().generate(messages)

    @asynccontextmanager
    async def open_services(config):
        def create_service(top_k, max_chunk_chars):
            return ChatService(
                Embeddings(), SearchWithExtraChunk(max_chunk_chars), RecordingGeneration(),
                dimension=2, top_k=top_k, scope_description=config.chat_scope_description,
                max_cosine_distance=None, max_prompt_tokens=322, request_timeout=1,
            )

        yield create_service

    def judge_provider(request):
        assert request.url.path == "/v1/chat/completions"
        payload = json.loads(request.content)
        assert payload["model"] == "test-judge"
        assert payload["messages"][0]["role"] == "system"
        data = json.loads(payload["messages"][1]["content"])
        question = data["question"]
        judged[question] = data
        has_context = bool(data["fragments"])
        fragment_ids = [42] if has_context else []
        if question == "Чужой ID?":
            fragment_ids = [999]
        rationale = {"reason": "Оценка по контексту.", "fragment_ids": fragment_ids}
        scores = {name: {"score": 2, **rationale} for name in (
            "relevance", "groundedness", "completeness", "abstention",
        )}
        if not has_context:
            scores["groundedness"]["score"] = scores["completeness"]["score"] = None
        verdict = {
            "answerability": {"status": "full" if has_context else "insufficient", **rationale},
            "scores": scores,
            "claim_issues": [],
        }
        content = "не JSON" if question == "Невалидный JSON?" else json.dumps(verdict)
        return httpx.Response(200, json={"choices": [{"message": {"content": content}, "finish_reason": "stop"}]})

    monkeypatch.setattr(judge_rag, "open_chat_services", open_services)
    monkeypatch.setattr(judge_rag, "Settings", lambda: settings)
    monkeypatch.setattr(judge_rag, "model_client", lambda base_url, key, timeout: httpx.AsyncClient(
        base_url=base_url, timeout=timeout, transport=httpx.MockTransport(judge_provider),
    ))

    status = judge_rag.main([
        str(dataset), "--output", str(output), "--judge-base-url", "http://judge", "--judge-model", "test-judge",
    ])

    assert status == 1
    first = judged[questions[0]]
    assert first["answer"] == "Через HR-ПОРТАЛ. [chunk:43]"
    assert first["fragments"] == [
        {"id": chunk["chunk_id"], "title": chunk["title"], "text": chunk["text"]}
        for chunk in generated[questions[0]]
    ]
    assert [fragment["id"] for fragment in first["fragments"]] == [42, 43]
    assert first["fragments"][0]["text"] == FIRST.text[:16]
    assert questions[1] not in judged
    assert judged[questions[-1]] == {"question": questions[-1], "answer": NO_ANSWER, "fragments": []}

    report_text = output.read_text(encoding="utf-8")
    assert FIRST.text[:16] not in report_text
    assert "postgresql://" not in report_text
    report = json.loads(report_text)
    assert report["judge_model"] == "test-judge"
    success, chat_failure, bad_id, bad_json, abstention = report["results"]
    assert success["context_chunk_ids"] == [42, 43]
    assert success["evaluation"]["scores"]["groundedness"] == {
        "score": 2, "reason": "Оценка по контексту.", "fragment_ids": [42],
    }
    assert chat_failure["error_stage"] == "chat"
    assert chat_failure["error_code"] == "generation_unavailable"
    assert bad_id["error_stage"] == bad_json["error_stage"] == "judge"
    assert bad_id["error_code"] == "judge_invalid_fragment_ids"
    assert bad_json["error_code"] == "judge_invalid_response"
    assert abstention["evaluation"]["scores"]["groundedness"]["score"] is None
