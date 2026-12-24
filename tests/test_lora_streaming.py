import asyncio
import json

import httpx
import pytest

from app.clients.generation import VllmGeneration
from app.errors import DependencyTimeout, DependencyUnavailable
from app.telemetry import request_id_var
from experiments.lora.api_report import stream_report
from experiments.lora.api_run import Observations
from experiments.lora.streaming import TimedGeneration, consume


def event(content=None, reason=None):
    choice = {"index": 0, "delta": {"content": content}, "finish_reason": reason}
    return "data: " + json.dumps({"choices": [choice]})


async def lines(*events):
    for line in events:
        yield line


def test_stream_first_visible_delta_once_and_full_answer():
    seen = []

    async def stream():
        yield ": keepalive"
        yield ""
        yield event()
        yield event(" ")
        assert not seen
        yield event("Ответ")
        assert seen == [1]
        yield event(" ")
        yield event("[chunk:1]", "stop")
        yield 'data: {"choices":[],"usage":{"completion_tokens":9}}'
        yield "data: [DONE]"

    result = asyncio.run(consume(stream(), lambda: seen.append(1)))
    assert result == ("Ответ [chunk:1]", "stop", {"completion_tokens": 9})
    assert seen == [1]


@pytest.mark.parametrize("events, code", [
    ([event("abc", "length"), "data: [DONE]"], "generation_output_limit"),
    ([event("abc", "stop")], "generation_invalid_response"),
    ([event("abc"), "data: [DONE]"], "generation_invalid_response"),
    ([event(" ", "stop"), "data: [DONE]"], "generation_invalid_response"),
    (['data: {"error":{}}', "data: [DONE]"], "generation_invalid_response"),
])
def test_stream_rejects_incomplete_answers(events, code):
    with pytest.raises(DependencyUnavailable) as error:
        asyncio.run(consume(lines(*events), lambda: None))
    assert error.value.code == code


def test_timings_exclude_refusals_and_match_ordered_context():
    a = dict(id="1", status=200, outcome="answered", context=[1, 2], sources=[1], gold=[1],
             ttft_ms=10, rag_ttft_ms=20, http_ms=30, output_tokens=2)
    b = dict(a, id="2", ttft_ms=15)
    c = dict(a, id="3", outcome="model_abstained", ttft_ms=1, sources=[], gold=[])
    d = dict(id="4", status=200, outcome="no_relevant_chunks", http_ms=1, sources=[], gold=[])
    stats = stream_report({"a": [a, b, c, d], "b": [a, dict(b, context=[2, 1]), c, d]})["a"]
    assert stats["answers"]["n"] == 2
    assert stats["answers"]["ttft_ms"] == {"p50": 10, "p95": 15}
    assert stats["common_answers"]["n"] == 1
    assert stats["common_answers"]["rag_ttft_ms"]["p50"] == 20
    assert stats["overall"]["n"] == 4


def test_stream_only_final_answer_and_keep_generation_settings():
    async def provider(request):
        body = json.loads(request.content)
        assert body["chat_template_kwargs"]["enable_thinking"] is False
        if body.get("stream"):
            assert body["temperature"] == 0 and body["max_tokens"] == 128
            return httpx.Response(200, text=event("OK", "stop") + "\n\ndata: [DONE]\n")
        return httpx.Response(200, json={"choices": [
            {"message": {"content": "IN_SCOPE"}, "finish_reason": "stop"},
        ]})

    async def run():
        metrics = Observations()
        async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(provider)) as client:
            model = TimedGeneration(VllmGeneration(client, "test", 1, 1, 128, False), metrics)
            assert await model.check_scope([]) and not metrics.data
            assert await model.generate([]) == "OK"
            row = metrics.data[request_id_var.get()]
            assert row["ttft_ms"] > 0
            first = row["first_text_at"]
            await model.generate([])
            assert row["first_text_at"] == first

    asyncio.run(run())


def test_stream_timeout_preserves_dependency_error():
    async def provider(request):
        raise httpx.ReadTimeout("timeout")

    async def run():
        async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(provider)) as client:
            model = TimedGeneration(VllmGeneration(client, "test", 1, 1, 128, False), Observations())
            with pytest.raises(DependencyTimeout) as error:
                await model.generate([])
            assert error.value.code == "generation_timeout"

    asyncio.run(run())
