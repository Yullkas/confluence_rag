"""Time the first nonblank answer delta inside the isolated benchmark server."""
import asyncio
import json
from contextlib import nullcontext
from time import perf_counter

import httpx

from app.clients.generation import TEMPERATURE, VllmGeneration
from app.errors import DependencyTimeout, DependencyUnavailable
from app.telemetry import elapsed_ms, request_id_var


async def consume(lines, first_text):
    parts = []
    reason = usage = None
    invalid = "generation_invalid_response"
    async for line in lines:
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        event = json.loads(data)
        if "error" in event:
            raise DependencyUnavailable(invalid)
        if event.get("usage") is not None:
            usage = event["usage"]
        for choice in event["choices"]:
            if choice["index"] != 0 or reason is not None:
                raise DependencyUnavailable(invalid)
            content = choice["delta"].get("content")
            if content and (parts or content.strip()):
                if not parts:
                    first_text()
                parts.append(content)
            if choice.get("finish_reason"):
                reason = choice["finish_reason"]
    else:
        raise DependencyUnavailable(invalid)
    if reason == "length":
        raise DependencyUnavailable("generation_output_limit")
    if reason != "stop" or not parts:
        raise DependencyUnavailable(invalid)
    return "".join(parts).strip(), reason, usage


class TimedGeneration(VllmGeneration):
    """Keep normal scope and tokenization requests. Stream final generation only."""

    def __init__(self, base, metrics):
        super().__init__(base.client, base.model, base.tokenize_timeout, base.generation_timeout,
                         base.max_answer_tokens, base.enable_thinking, slots=base.slots)
        self.metrics = metrics

    async def generate(self, messages):
        payload = self._chat_payload(messages)
        payload.update(temperature=TEMPERATURE, max_tokens=self.max_answer_tokens,
                       stream=True, stream_options={"include_usage": True})
        try:
            async with self.slots.acquire("generation") if self.slots else nullcontext():
                return await asyncio.wait_for(self._read(payload), self.generation_timeout)
        except (asyncio.TimeoutError, httpx.TimeoutException) as exc:
            raise DependencyTimeout("generation_timeout") from exc
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code in {408, 504}:
                raise DependencyTimeout("generation_timeout") from exc
            raise DependencyUnavailable("generation_unavailable") from exc
        except httpx.RequestError as exc:
            raise DependencyUnavailable("generation_unavailable") from exc
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise DependencyUnavailable("generation_invalid_response") from exc

    async def _read(self, payload):
        row = self.metrics.data[request_id_var.get()]

        def first_text():
            now = perf_counter()
            row.setdefault("ttft_ms", round((now - start) * 1000, 3))
            row.setdefault("first_text_at", now)

        start = perf_counter()
        async with self.client.stream("POST", "v1/chat/completions", json=payload) as response:
            response.raise_for_status()
            answer, reason, usage = await consume(response.aiter_lines(), first_text)
        self._log_completion("generation", reason, usage, elapsed_ms(start),
                             self.max_answer_tokens, self.enable_thinking)
        return answer
