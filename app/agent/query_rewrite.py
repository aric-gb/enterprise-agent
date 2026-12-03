from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

FOLLOW_UP_PREFIXES = (
    "那",
    "那么",
    "还有",
    "再",
    "然后",
    "如果",
)

FOLLOW_UP_MARKERS = (
    "这个",
    "该问题",
    "上面",
    "刚才",
    "它",
    "其",
)

MAX_PREVIOUS_QUERY_CHARACTERS = 600
MAX_REWRITTEN_QUERY_CHARACTERS = 1_000


def normalize_query(query: str) -> str:
    return re.sub(r"\s+", " ", query.strip())


def is_contextual_follow_up(query: str) -> bool:
    normalized = normalize_query(query)

    if not normalized:
        return False

    return (
        normalized.startswith(FOLLOW_UP_PREFIXES)
        or any(marker in normalized for marker in FOLLOW_UP_MARKERS)
        or (len(normalized) <= 12 and normalized.endswith("呢"))
    )


def rewrite_follow_up_query(
    query: str,
    history: Sequence[Mapping[str, Any]],
) -> str:
    normalized_query = normalize_query(query)

    if not normalized_query or not is_contextual_follow_up(normalized_query):
        return normalized_query

    previous_user_message = next(
        (
            normalize_query(str(message.get("content", "")))
            for message in reversed(history)
            if message.get("role") == "user"
            and str(message.get("content", "")).strip()
        ),
        "",
    )

    if not previous_user_message:
        return normalized_query

    previous_user_message = previous_user_message[
        :MAX_PREVIOUS_QUERY_CHARACTERS
    ]

    rewritten = (
        f"上一轮问题：{previous_user_message}；"
        f"当前追问：{normalized_query}"
    )

    return rewritten[:MAX_REWRITTEN_QUERY_CHARACTERS]

