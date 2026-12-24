import logging
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import psutil
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.chat import chat_error_response, router
from app.api.health import router as health_router
from app.config import Settings
from app.errors import ChatError
from app.gpu_metrics import gpu_memory_logging
from app.runtime import open_runtime
from app.services.chat import ChatService
from app.services.load import ChatAdmission
from app.services.readiness import Readiness
from app.telemetry import elapsed_ms, log_event

logger = logging.getLogger(__name__)
web_directory = Path(__file__).with_name("web")


def create_app(
    settings: Settings | None = None, chat_service: ChatService | None = None,
    readiness: Readiness | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        logging.getLogger("httpx").setLevel(logging.WARNING)
        config = settings if settings is not None else Settings()
        app.state.settings = config
        app.state.process = psutil.Process()
        app.state.admission = ChatAdmission(config)

        async with AsyncExitStack() as stack:
            if config.gpu_metrics_interval is not None:
                await stack.enter_async_context(gpu_memory_logging(config.gpu_metrics_interval))
            if chat_service is None:
                runtime = await stack.enter_async_context(open_runtime(config))
                app.state.chat_service = runtime.create_service(config.top_k, config.max_chunk_chars)
                app.state.readiness = readiness or runtime.readiness
            else:
                app.state.chat_service = chat_service
                app.state.readiness = readiness
            yield

    app = FastAPI(title="Чат по базе знаний", lifespan=lifespan)
    app.add_exception_handler(ChatError, chat_error_response)
    app.include_router(router)
    app.include_router(health_router)
    app.mount("/assets", StaticFiles(directory=web_directory / "assets"), name="chat-assets")

    @app.get("/", include_in_schema=False)
    async def chat_page() -> FileResponse:
        return FileResponse(web_directory / "index.html", media_type="text/html")

    @app.middleware("http")
    async def add_request_id(request: Request, call_next):
        request_id = uuid4().hex
        request.state.request_id = request_id
        started = perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        duration_ms = elapsed_ms(started)
        process = request.app.state.process
        try:
            rss_bytes = process.memory_info().rss
        except (psutil.Error, OSError):
            rss_bytes = None
        log_event(
            logger, "http_request",
            request_id=request_id,
            status_code=response.status_code,
            error_code=getattr(request.state, "error_code", None),
            duration_ms=duration_ms,
            api_pid=process.pid,
            api_rss_bytes=rss_bytes,
        )
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        request.state.error_code = "invalid_request"
        return JSONResponse(
            status_code=422,
            content={"detail": {
                "code": "invalid_request",
                "message": "Проверьте параметры запроса. Сообщение должно содержать от 1 до 4000 символов.",
            }},
        )

    return app


app = create_app()
