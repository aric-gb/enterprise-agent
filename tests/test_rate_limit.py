from __future__ import annotations

from app.security.rate_limit import InMemoryRateLimiter


def test_rate_limiter_rejects_requests_after_limit() -> None:
    limiter = InMemoryRateLimiter()

    first = limiter.check("employee:1", limit=2)
    second = limiter.check("employee:1", limit=2)
    third = limiter.check("employee:1", limit=2)

    assert first.allowed is True
    assert first.remaining == 1
    assert second.allowed is True
    assert second.remaining == 0
    assert third.allowed is False
    assert third.retry_after_seconds >= 1


def test_rate_limiter_isolated_by_key() -> None:
    limiter = InMemoryRateLimiter()

    assert limiter.check("employee:1", limit=1).allowed is True
    assert limiter.check("employee:1", limit=1).allowed is False
    assert limiter.check("employee:2", limit=1).allowed is True
