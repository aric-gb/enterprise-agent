from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import UUID, uuid4

import tiktoken
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import ChatMessage, ChatSession

DEFAULT_HISTORY_MESSAGE_LIMIT = 100
DEFAULT_HISTORY_TOKEN_BUDGET = 3_000
MESSAGE_OVERHEAD_TOKENS = 4
SUMMARY_MAX_CHARACTERS = 1_200
SUMMARY_ITEM_MAX_CHARACTERS = 160
SUMMARY_ITEMS_PER_SIDE = 5
TICKET_PATTERN = re.compile(r"\bTKT-[A-Za-z0-9-]+\b")

TOKEN_ENCODER = tiktoken.get_encoding("cl100k_base")


class ConversationSessionNotFound(RuntimeError):
    """请求的会话不存在。"""


def count_tokens(text: str) -> int:
    return len(TOKEN_ENCODER.encode(text))


def get_or_create_session(
    db: Session,
    session_id: UUID | None,
) -> ChatSession:
    if session_id is None:
        session = ChatSession(id=uuid4())
        db.add(session)
        db.flush()
        return session

    session = db.get(ChatSession, session_id)

    if session is None:
        raise ConversationSessionNotFound(f"会话不存在：{session_id}")

    return session


def load_history(
    db: Session,
    session: ChatSession,
    *,
    limit: int = DEFAULT_HISTORY_MESSAGE_LIMIT,
    max_tokens: int = DEFAULT_HISTORY_TOKEN_BUDGET,
) -> HistorySelection:
    statement = (
        select(ChatMessage)
        .where(ChatMessage.session_id == session.id)
        .order_by(ChatMessage.id.desc())
        .limit(limit)
    )

    messages = list(db.scalars(statement).all())
    messages.reverse()

    return select_history_within_budget(
        messages,
        max_tokens=max_tokens,
    )


def append_turn(
    db: Session,
    *,
    session: ChatSession,
    user_message: str,
    assistant_message: str,
    sources: list[dict],
    tool_trace: list[dict],
    summary: str | None = None,
) -> None:
    now = datetime.now(timezone.utc)

    db.add_all(
        [
            ChatMessage(
                session_id=session.id,
                role="user",
                content=user_message,
                token_count=count_tokens(user_message),
            ),
            ChatMessage(
                session_id=session.id,
                role="assistant",
                content=assistant_message,
                sources=sources,
                tool_trace=tool_trace,
                token_count=count_tokens(assistant_message),
            ),
        ]
    )

    session.updated_at = now

    if summary:
        session.summary = summary
        session.summary_updated_at = now


@dataclass(frozen=True)
class HistorySelection:
    messages: list[dict[str, str]]
    omitted_messages: list[dict[str, str]]
    summary: str
    token_count: int
    omitted_count: int


def build_structured_summary(
    messages: Sequence[dict[str, str]],
    *,
    max_characters: int = SUMMARY_MAX_CHARACTERS,
) -> str:
    if not messages:
        return ""

    ticket_numbers = sorted(
        {
            ticket
            for message in messages
            for ticket in TICKET_PATTERN.findall(message["content"])
        }
    )

    # 保留最早和最近的省略消息，避免只留下中间片段。
    if len(messages) <= SUMMARY_ITEMS_PER_SIDE * 2:
        representative_messages = messages
    else:
        representative_messages = [
            *messages[:SUMMARY_ITEMS_PER_SIDE],
            *messages[-SUMMARY_ITEMS_PER_SIDE:],
        ]

    lines = ["历史对话压缩摘要："]

    if ticket_numbers:
        lines.append("涉及工单：" + "、".join(ticket_numbers))

    for message in representative_messages:
        role_label = "用户" if message["role"] == "user" else "助手"
        content = re.sub(
            r"\s+",
            " ",
            message["content"],
        ).strip()

        if len(content) > SUMMARY_ITEM_MAX_CHARACTERS:
            content = content[: SUMMARY_ITEM_MAX_CHARACTERS - 3] + "..."

        lines.append(f"- {role_label}：{content}")

    summary = "\n".join(lines)

    if len(summary) > max_characters:
        summary = summary[: max_characters - 3] + "..."

    return summary


def select_history_within_budget(
    messages: Sequence[ChatMessage],
    *,
    max_tokens: int = DEFAULT_HISTORY_TOKEN_BUDGET,
) -> HistorySelection:
    if max_tokens <= 0:
        raise ValueError("max_tokens 必须大于 0")

    eligible_messages = [
        message for message in messages if message.role in {"user", "assistant"}
    ]

    selected_reversed: list[dict[str, str]] = []
    used_tokens = 0

    for message in reversed(eligible_messages):
        calculated_tokens = count_tokens(message.content)
        message_tokens = (
            max(message.token_count or 0, calculated_tokens) + MESSAGE_OVERHEAD_TOKENS
        )

        if used_tokens + message_tokens > max_tokens:
            break

        selected_reversed.append(
            {
                "role": message.role,
                "content": message.content,
            }
        )
        used_tokens += message_tokens

    selected_reversed.reverse()

    selected_count = len(selected_reversed)
    omitted_messages = [
        {
            "role": message.role,
            "content": message.content,
        }
        for message in eligible_messages[: len(eligible_messages) - selected_count]
    ]

    return HistorySelection(
        messages=selected_reversed,
        omitted_messages=omitted_messages,
        summary=build_structured_summary(omitted_messages),
        token_count=used_tokens,
        omitted_count=len(omitted_messages),
    )
