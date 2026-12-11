from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from functools import lru_cache
from typing import TypeVar

from app.config import get_settings

ResultT = TypeVar("ResultT")


class ToolTimeoutError(TimeoutError):
    """工具超过允许等待时间。"""


@lru_cache
def _executor() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(
        max_workers=get_settings().tool_timeout_max_workers,
        thread_name_prefix="agent-tool",
    )


def run_with_timeout(
    operation: Callable[[], ResultT],
    *,
    timeout_seconds: float | None = None,
    tool_name: str = "tool",
) -> ResultT:
    timeout = (
        timeout_seconds
        if timeout_seconds is not None
        else get_settings().tool_timeout_seconds
    )
    future = _executor().submit(operation)

    try:
        return future.result(timeout=timeout)
    except FutureTimeoutError as exc:
        future.cancel()
        raise ToolTimeoutError(
            f"工具 {tool_name} 执行超过 {timeout:g} 秒"
        ) from exc
