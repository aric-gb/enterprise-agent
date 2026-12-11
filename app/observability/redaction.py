from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from typing import Any

_SENSITIVE_KEY_PATTERN = re.compile(
    r"(authorization|cookie|set-cookie|api[_-]?key|password|passwd|"
    r"secret|token|access[_-]?token|refresh[_-]?token|session[_-]?token|"
    r"private[_-]?key)",
    re.IGNORECASE,
)
_TOKEN_METRIC_KEYS = {
    "token_usage",
    "input_tokens",
    "output_tokens",
    "total_tokens",
}
_BEARER_PATTERN = re.compile(
    r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+"
)
_SENSITIVE_ASSIGNMENT_PATTERN = re.compile(
    r"(?i)\b(password|passwd|secret|token|api[_-]?key|"
    r"access[_-]?token|refresh[_-]?token|authorization)\b"
    r"(\s*[:=]\s*)"
    r"(\"[^\"]*\"|'[^']*'|[^\s,;}\]]+)"
)
_EMAIL_PATTERN = re.compile(
    r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
    re.IGNORECASE,
)
_PHONE_PATTERN = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_CHINESE_ID_PATTERN = re.compile(
    r"(?<!\d)[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])"
    r"(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)"
)


def redact_text(value: str) -> str:
    text = _BEARER_PATTERN.sub("Bearer [REDACTED]", value)
    text = _SENSITIVE_ASSIGNMENT_PATTERN.sub(
        lambda match: f"{match.group(1)}{match.group(2)}[REDACTED]",
        text,
    )
    text = _EMAIL_PATTERN.sub("[REDACTED_EMAIL]", text)
    text = _PHONE_PATTERN.sub("[REDACTED_PHONE]", text)
    return _CHINESE_ID_PATTERN.sub("[REDACTED_ID]", text)


def redact_data(value: Any) -> Any:
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, child in value.items():
            key_text = str(key)
            if key_text in _TOKEN_METRIC_KEYS:
                result[key_text] = redact_data(child)
            elif _SENSITIVE_KEY_PATTERN.search(key_text):
                result[key_text] = "[REDACTED]"
            else:
                result[key_text] = redact_data(child)
        return result

    if isinstance(value, (list, tuple, set)):
        return [redact_data(child) for child in value]

    if isinstance(value, str):
        return redact_text(value)

    return value


class SensitiveDataLogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            try:
                rendered = record.getMessage()
            except (TypeError, ValueError):
                rendered = record.msg
            record.msg = redact_text(rendered)
            record.args = ()
        elif record.msg is not None:
            record.msg = redact_data(record.msg)
            if isinstance(record.args, Mapping):
                record.args = redact_data(record.args)
            elif isinstance(record.args, tuple):
                record.args = tuple(
                    redact_data(value) for value in record.args
                )

        if record.exc_info:
            exception_text = logging.Formatter().formatException(
                record.exc_info
            )
            record.exc_text = redact_text(exception_text)
            record.exc_info = None

        return True


_FILTER = SensitiveDataLogFilter()


def install_log_redaction() -> None:
    for logger_name in (
        "",
        "app",
        "uvicorn",
        "uvicorn.error",
        "uvicorn.access",
    ):
        logger = logging.getLogger(logger_name)
        if _FILTER not in logger.filters:
            logger.addFilter(_FILTER)
        for handler in logger.handlers:
            if _FILTER not in handler.filters:
                handler.addFilter(_FILTER)

    if logging.lastResort is not None:
        if _FILTER not in logging.lastResort.filters:
            logging.lastResort.addFilter(_FILTER)
