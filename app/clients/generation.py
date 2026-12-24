import logging
from time import perf_counter
from typing import Annotated

import httpx
from pydantic import BaseModel, Field, ValidationError

from app.clients.http import ModelSlots, post_json
from app.errors import DependencyUnavailable
from app.telemetry import elapsed_ms, log_event, request_id_var

logger = logging.getLogger(__name__)
TEMPERATURE = 0
SCOPE_MAX_TOKENS = 16
FOLLOWUP_MAX_TOKENS = 256
FINISH_REASONS = {"stop", "length", "tool_calls", "function_call", "content_filter"}
TokenCount = Annotated[int, Field(ge=0, le=2**53 - 1)]


class TokenizeResponse(BaseModel):
    count: int = Field(ge=0)


class AssistantMessage(BaseModel):
    content: str | None = None


class Choice(BaseModel):
    message: AssistantMessage
    finish_reason: str


class ChatCompletion(BaseModel):
    choices: list[Choice]
    usage: object = None


class PromptTokensDetails(BaseModel):
    cached_tokens: TokenCount | None = None


class CompletionUsage(BaseModel):
    prompt_tokens: TokenCount | None = None
    completion_tokens: TokenCount | None = None
    total_tokens: TokenCount | None = None
    prompt_tokens_details: PromptTokensDetails | None = None


class VllmGeneration:
    def __init__(
        self, client: httpx.AsyncClient, model: str, tokenize_timeout: float,
        generation_timeout: float, max_answer_tokens: int, enable_thinking: bool | None,
        *, slots: ModelSlots | None = None,
    ):
        self.client = client
        self.slots = slots
        self.model = model
        self.tokenize_timeout = tokenize_timeout
        self.generation_timeout = generation_timeout
        self.max_answer_tokens = max_answer_tokens
        self.enable_thinking = enable_thinking
        if self.enable_thinking is None and model in {"Qwen/Qwen3-8B-FP8", "Qwen/Qwen3-8B"}:
            self.enable_thinking = False

    def _chat_payload(self, messages: list[dict[str, str]]) -> dict:
        payload = {"model": self.model, "messages": messages, "add_generation_prompt": True}
        if self.enable_thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": self.enable_thinking}
        return payload

    async def count_tokens(self, messages: list[dict[str, str]]) -> int:
        response = await post_json(
            self.client, "tokenize", self._chat_payload(messages), self.tokenize_timeout, "tokenize", self.slots,
        )
        try:
            return TokenizeResponse.model_validate(response, strict=True).count
        except ValidationError as exc:
            raise DependencyUnavailable("tokenize_invalid_response") from exc

    async def check_scope(self, messages: list[dict[str, str]]) -> bool:
        decision = await self._scope_decision(messages, SCOPE_MAX_TOKENS)
        if decision not in {"IN_SCOPE", "OUT_OF_SCOPE"}:
            raise DependencyUnavailable("scope_check_invalid_response")
        return decision == "IN_SCOPE"

    async def resolve_question(self, messages: list[dict[str, str]]) -> str | None:
        decision = await self._scope_decision(messages, FOLLOWUP_MAX_TOKENS)
        if decision == "OUT_OF_SCOPE":
            return None
        lines = decision.splitlines()
        if len(lines) == 2 and lines[0].strip() == "IN_SCOPE":
            query = lines[1].strip()
            if 0 < len(query) <= 4000:
                return query
        raise DependencyUnavailable("scope_check_invalid_response")

    async def _scope_decision(self, messages: list[dict[str, str]], max_tokens: int) -> str:
        payload = self._chat_payload(messages)
        if self.enable_thinking is True:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        return await self._complete(payload, stage="scope_check", max_tokens=max_tokens)

    async def generate(self, messages: list[dict[str, str]]) -> str:
        return await self._complete(
            self._chat_payload(messages), stage="generation", max_tokens=self.max_answer_tokens,
        )

    async def _complete(self, payload: dict, *, stage: str, max_tokens: int) -> str:
        payload.update(temperature=TEMPERATURE, max_tokens=max_tokens)
        started = perf_counter()
        response = await post_json(
            self.client, "v1/chat/completions", payload, self.generation_timeout, stage, self.slots,
        )
        duration_ms = elapsed_ms(started)
        try:
            parsed = ChatCompletion.model_validate(response, strict=True)
        except ValidationError as exc:
            raise DependencyUnavailable(f"{stage}_invalid_response") from exc
        if len(parsed.choices) != 1:
            raise DependencyUnavailable(f"{stage}_invalid_response")
        choice = parsed.choices[0]
        self._log_completion(
            stage, choice.finish_reason, parsed.usage, duration_ms, max_tokens,
            payload.get("chat_template_kwargs", {}).get("enable_thinking"),
        )
        if stage == "generation" and choice.finish_reason == "length":
            raise DependencyUnavailable("generation_output_limit")
        if choice.finish_reason != "stop" or choice.message.content is None:
            raise DependencyUnavailable(f"{stage}_invalid_response")
        answer = choice.message.content.strip()
        if not answer:
            raise DependencyUnavailable(f"{stage}_invalid_response")
        return answer

    def _log_completion(
        self, stage: str, finish_reason: str, raw_usage: object, duration_ms: float,
        max_tokens: int, enable_thinking: bool | None,
    ) -> None:
        try:
            usage = CompletionUsage.model_validate(raw_usage, strict=True) if raw_usage is not None else None
        except ValidationError:
            usage = None
        completion_tokens = usage.completion_tokens if usage else None
        tokens_per_second = (
            round(completion_tokens * 1000 / duration_ms, 2)
            if completion_tokens is not None and duration_ms > 0 else None
        )
        log_event(
            logger, f"{stage}_completion",
            request_id=request_id_var.get(),
            generation_model=self.model,
            duration_ms=duration_ms,
            temperature=TEMPERATURE,
            enable_thinking=enable_thinking,
            max_answer_tokens=max_tokens,
            finish_reason=finish_reason if finish_reason in FINISH_REASONS else "other",
            prompt_tokens=usage.prompt_tokens if usage else None,
            completion_tokens=completion_tokens,
            total_tokens=usage.total_tokens if usage else None,
            cached_prompt_tokens=usage.prompt_tokens_details.cached_tokens if usage and usage.prompt_tokens_details else None,
            completion_tokens_per_second=tokens_per_second,
        )
