import json
import logging
from contextvars import ContextVar
from datetime import datetime, timezone
from time import perf_counter

request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)


def elapsed_ms(started: float) -> float:
    return round((perf_counter() - started) * 1000, 3)


def log_event(logger: logging.Logger, event: str, *, level: int = logging.INFO, **fields: object) -> None:
    if logger.isEnabledFor(level):
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": logging.getLevelName(level),
            "event": event,
            **fields,
        }
        logger.log(level, "%s", json.dumps(record, separators=(",", ":"), allow_nan=False))
