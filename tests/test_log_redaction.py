from __future__ import annotations

import logging

from app.observability.redaction import (
    SensitiveDataLogFilter,
    redact_data,
    redact_text,
)


def test_structured_redaction_preserves_token_metrics() -> None:
    redacted = redact_data(
        {
            "Authorization": "Bearer secret.jwt.value",
            "password": "do-not-log",
            "email": "alice@example.com",
            "token_usage": {"total_tokens": 123},
        }
    )

    assert redacted["Authorization"] == "[REDACTED]"
    assert redacted["password"] == "[REDACTED]"
    assert redacted["email"] == "[REDACTED_EMAIL]"
    assert redacted["token_usage"]["total_tokens"] == 123


def test_text_redaction_removes_credentials_and_personal_data() -> None:
    text = redact_text(
        "Authorization: Bearer abc.def.ghi "
        "email alice@example.com phone 13800138000"
    )

    assert "abc.def.ghi" not in text
    assert "alice@example.com" not in text
    assert "13800138000" not in text
    assert "[REDACTED_EMAIL]" in text
    assert "[REDACTED_PHONE]" in text


def test_log_filter_redacts_message_and_arguments() -> None:
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="token=%s email=%s",
        args=("secret-value", "alice@example.com"),
        exc_info=None,
    )

    SensitiveDataLogFilter().filter(record)
    rendered = record.getMessage()

    assert "secret-value" not in rendered
    assert "alice@example.com" not in rendered
