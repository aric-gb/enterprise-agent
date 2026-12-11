from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass

from fastapi import Depends, HTTPException, Request, status

from app.config import get_settings
from app.security.auth import Principal, get_current_principal


@dataclass(frozen=True)
class RateLimitResult:
    allowed: bool
    remaining: int
    retry_after_seconds: int


class InMemoryRateLimiter:
    """单进程滑动窗口限流器；多实例生产环境应替换为 Redis。"""

    def __init__(self) -> None:
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(
        self,
        key: str,
        *,
        limit: int,
        window_seconds: int = 60,
    ) -> RateLimitResult:
        now = time.monotonic()
        cutoff = now - window_seconds

        with self._lock:
            events = self._events[key]
            while events and events[0] <= cutoff:
                events.popleft()

            if len(events) >= limit:
                retry_after = max(
                    1,
                    int(window_seconds - (now - events[0])) + 1,
                )
                return RateLimitResult(
                    allowed=False,
                    remaining=0,
                    retry_after_seconds=retry_after,
                )

            events.append(now)
            return RateLimitResult(
                allowed=True,
                remaining=max(0, limit - len(events)),
                retry_after_seconds=0,
            )

    def clear(self) -> None:
        with self._lock:
            self._events.clear()


_chat_limiter = InMemoryRateLimiter()
_task_limiter = InMemoryRateLimiter()


def _request_key(
    request: Request,
    principal: Principal | None,
    category: str,
) -> str:
    actor = (
        f"employee:{principal.employee_id}"
        if principal is not None
        else f"client:{request.client.host if request.client else 'unknown'}"
    )
    return f"{category}:{actor}"


def _enforce(
    request: Request,
    principal: Principal | None,
    *,
    category: str,
    limit: int,
) -> None:
    if not get_settings().rate_limit_enabled:
        return

    result = (
        _chat_limiter.check(
            _request_key(request, principal, category),
            limit=limit,
        )
        if category == "chat"
        else _task_limiter.check(
            _request_key(request, principal, category),
            limit=limit,
        )
    )
    if result.allowed:
        return

    raise HTTPException(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        detail="请求过于频繁，请稍后重试",
        headers={
            "Retry-After": str(result.retry_after_seconds),
            "X-RateLimit-Limit": str(limit),
            "X-RateLimit-Remaining": "0",
        },
    )


def enforce_chat_rate_limit(
    request: Request,
    principal: Principal | None = Depends(get_current_principal),
) -> None:
    _enforce(
        request,
        principal,
        category="chat",
        limit=get_settings().rate_limit_chat_per_minute,
    )


def enforce_task_rate_limit(
    request: Request,
    principal: Principal | None = Depends(get_current_principal),
) -> None:
    _enforce(
        request,
        principal,
        category="task",
        limit=get_settings().rate_limit_task_per_minute,
    )


def clear_rate_limits() -> None:
    _chat_limiter.clear()
    _task_limiter.clear()
