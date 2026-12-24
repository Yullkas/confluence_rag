"""Проверки процесса и готовности зависимостей без пользовательских данных."""

from typing import Literal

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel

from app.services.readiness import CheckStatus, Readiness

router = APIRouter(prefix="/health")


class ReadinessResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    checks: dict[str, CheckStatus]


@router.get("/live", include_in_schema=False)
async def liveness() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/ready", responses={503: {"model": ReadinessResponse}, 504: {"model": ReadinessResponse}})
async def readiness(request: Request, response: Response) -> ReadinessResponse:
    response.headers["Cache-Control"] = "no-store"
    monitor: Readiness | None = request.app.state.readiness
    checks = await monitor.run() if monitor else {}
    if checks and all(status == "ok" for status in checks.values()):
        return ReadinessResponse(status="ready", checks=checks)

    timed_out = "timeout" in checks.values()
    request.state.error_code = "readiness_timeout" if timed_out else "dependency_unavailable"
    response.status_code = 504 if timed_out else 503
    return ReadinessResponse(status="not_ready", checks=checks)
