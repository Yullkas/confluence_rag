import asyncio
import logging
import subprocess
from contextlib import asynccontextmanager, suppress

from app.telemetry import log_event

logger = logging.getLogger(__name__)


def read_gpu_memory() -> list[tuple[int, int, int]]:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
        timeout=2,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    readings = []
    for line in result.stdout.splitlines():
        try:
            index, used_mib, total_mib = map(int, line.split(","))
        except ValueError:
            continue
        readings.append((index, used_mib, total_mib))
    return readings


async def sample_gpu_memory(interval: float) -> None:
    unavailable = False
    while True:
        try:
            readings = await asyncio.to_thread(read_gpu_memory)
        except (OSError, subprocess.SubprocessError, UnicodeError):
            readings = []
        if not readings and not unavailable:
            log_event(logger, "gpu_memory_unavailable", level=logging.WARNING)
        unavailable = not readings
        for index, used_mib, total_mib in readings:
            log_event(logger, "gpu_memory", gpu_index=index, gpu_memory_used_mib=used_mib,
                      gpu_memory_total_mib=total_mib)
        await asyncio.sleep(interval)


@asynccontextmanager
async def gpu_memory_logging(interval: float):
    task = asyncio.create_task(sample_gpu_memory(interval))
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
