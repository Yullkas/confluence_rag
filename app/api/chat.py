from datetime import datetime
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import JSONResponse
from pydantic import AnyHttpUrl, BaseModel, Field, TypeAdapter, ValidationError, field_validator

from app.api.auth import require_chat_owner, router as session_router
from app.errors import ChatConflict, ChatError, ChatNotFound, DependencyTimeout, LoadRejected
from app.repositories.chunks import Chunk
from app.services.chat import ChatService

router = APIRouter(prefix="/api/v1")
router.include_router(session_router)
source_url = TypeAdapter(AnyHttpUrl)
LOAD_ERRORS = {
    "rate_limited": (429, "Превышен лимит вопросов за минуту."),
    "user_busy": (429, "Дождитесь ответа на предыдущий вопрос."),
    "queue_full": (503, "Очередь запросов заполнена."),
    "queue_timeout": (503, "Истекло время ожидания в очереди."),
}


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    chat_id: UUID | None = None
    message_id: UUID | None = None

    @field_validator("message")
    @classmethod
    def strip_message(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("message must contain a question")
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError("message must contain valid Unicode") from exc
        return value


class Source(BaseModel):
    article_id: int
    chunk_id: int
    title: str
    url: AnyHttpUrl | None

    @field_validator("url", mode="before")
    @classmethod
    def validate_source_url(cls, value: str | None) -> AnyHttpUrl | None:
        try:
            url = source_url.validate_python(value)
        except ValidationError:
            return None
        return url if url.username is None and url.password is None else None


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    chat_id: UUID | None = None
    message_id: UUID | None = None


class ChatSummaryResponse(BaseModel):
    chat_id: UUID
    title: str
    updated_at: datetime | None


class ChatListResponse(BaseModel):
    chats: list[ChatSummaryResponse]


class ChatTurnResponse(BaseModel):
    message_id: UUID
    question: str
    answer: str
    sources: list[Source]
    created_at: datetime | None


class ChatHistoryResponse(BaseModel):
    chat_id: UUID
    turns: list[ChatTurnResponse]


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    detail: ErrorDetail


def get_chat_service(request: Request) -> ChatService:
    return request.app.state.chat_service


Owner = Annotated[str, Depends(require_chat_owner)]
Service = Annotated[ChatService, Depends(get_chat_service)]


async def chat_error_response(request: Request, exc: ChatError) -> JSONResponse:
    request.state.error_code = exc.code
    headers = {"Cache-Control": "no-store"}
    if isinstance(exc, LoadRejected):
        status, message = LOAD_ERRORS[exc.code]
        headers["Retry-After"] = str(exc.retry_after)
    elif isinstance(exc, ChatNotFound):
        status, message = 404, "Диалог не найден. Начните новый диалог."
    elif isinstance(exc, ChatConflict):
        status = 409
        message = (
            "Этот идентификатор уже использован для другого сообщения."
            if exc.code == "message_id_conflict"
            else "Диалог обновился во время запроса. Повторите отправку."
        )
    elif isinstance(exc, DependencyTimeout):
        status, message = 504, "Превышено время ожидания ответа."
    else:
        status, message = 503, "Сервис временно недоступен."
    return JSONResponse(
        status_code=status, content={"detail": {"code": exc.code, "message": message}}, headers=headers,
    )


def _sources(chunks: list[Chunk]) -> list[Source]:
    return [Source.model_validate(chunk, from_attributes=True) for chunk in chunks]


@router.post(
    "/chat",
    response_model=ChatResponse,
    response_model_exclude_unset=True,
    responses={
        401: {"model": ErrorResponse, "description": "Требуется API-ключ"},
        404: {"model": ErrorResponse, "description": "Диалог не найден"},
        409: {"model": ErrorResponse, "description": "Конфликт сообщений"},
        422: {"model": ErrorResponse, "description": "Некорректный запрос"},
        429: {"model": ErrorResponse, "description": "Лимит пользователя или IP"},
        503: {"model": ErrorResponse, "description": "Перегрузка или сбой зависимости"},
        504: {"model": ErrorResponse, "description": "Тайм-аут"},
    },
)
async def chat(
    body: ChatRequest,
    request: Request,
    owner: Owner,
    service: Service,
) -> ChatResponse:
    address = request.client.host if request.client else "unknown"
    async with request.app.state.admission.admit(owner, address) as queue_wait:
        result = await service.answer(
            body.message, request.state.request_id, owner=owner, chat_id=body.chat_id,
            message_id=body.message_id, queue_wait=queue_wait,
        )

    ids = {"chat_id": result.chat_id, "message_id": result.message_id} if result.chat_id is not None else {}
    return ChatResponse(
        answer=result.answer,
        sources=_sources(result.sources),
        **ids,
    )


@router.get(
    "/chat",
    responses={
        401: {"model": ErrorResponse}, 503: {"model": ErrorResponse}, 504: {"model": ErrorResponse},
    },
)
async def list_chats(response: Response, owner: Owner, service: Service) -> ChatListResponse:
    response.headers["Cache-Control"] = "no-store"
    chats = await service.list_chats(owner)
    return ChatListResponse(chats=[ChatSummaryResponse.model_validate(chat, from_attributes=True) for chat in chats])


@router.get(
    "/chat/{chat_id}",
    responses={
        401: {"model": ErrorResponse}, 404: {"model": ErrorResponse},
        503: {"model": ErrorResponse}, 504: {"model": ErrorResponse},
    },
)
async def get_chat(
    chat_id: UUID, response: Response, owner: Owner, service: Service,
) -> ChatHistoryResponse:
    response.headers["Cache-Control"] = "no-store"
    turns = await service.get_chat_turns(owner, chat_id)
    return ChatHistoryResponse(chat_id=chat_id, turns=[
        ChatTurnResponse(
            message_id=entry.message_id, question=entry.turn.question, answer=entry.turn.answer,
            sources=_sources(entry.turn.sources),
            created_at=entry.created_at,
        )
        for entry in turns
    ])


@router.delete(
    "/chat/{chat_id}",
    status_code=204,
    response_class=Response,
    responses={
        401: {"model": ErrorResponse, "description": "Требуется API-ключ"},
        422: {"model": ErrorResponse, "description": "Некорректный идентификатор диалога"},
        503: {"model": ErrorResponse, "description": "История недоступна"},
        504: {"model": ErrorResponse, "description": "Тайм-аут"},
    },
)
async def delete_chat(
    chat_id: UUID,
    owner: Owner,
    service: Service,
) -> Response:
    await service.delete_chat(owner, chat_id)
    return Response(status_code=204)
