import httpx
from pydantic import BaseModel, FiniteFloat, ValidationError

from app.clients.http import ModelSlots, post_json
from app.errors import DependencyUnavailable


class EmbeddingItem(BaseModel):
    embedding: list[FiniteFloat]
    index: int | None = None


class EmbeddingResponse(BaseModel):
    data: list[EmbeddingItem]


class VllmEmbeddings:
    def __init__(
        self, client: httpx.AsyncClient, model: str, instruction: str, timeout: float,
        *, slots: ModelSlots | None = None,
    ):
        self.client = client
        self.slots = slots
        self.model = model
        self.instruction = instruction.strip()
        self.timeout = timeout

    async def embed_query(self, query: str) -> list[float]:
        model_input = f"Instruct: {self.instruction}\nQuery:{query}" if self.instruction else query
        payload = {"model": self.model, "input": model_input, "encoding_format": "float"}
        response = await post_json(self.client, "v1/embeddings", payload, self.timeout, "embedding", self.slots)

        try:
            parsed = EmbeddingResponse.model_validate(response, strict=True)
        except ValidationError as exc:
            raise DependencyUnavailable("embedding_invalid_response") from exc
        if len(parsed.data) != 1 or parsed.data[0].index not in (0, None):
            raise DependencyUnavailable("embedding_invalid_response")
        return parsed.data[0].embedding
