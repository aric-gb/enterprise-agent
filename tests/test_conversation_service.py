from types import SimpleNamespace

import pytest

from app.services.conversation_service import (
    MESSAGE_OVERHEAD_TOKENS,
    select_history_within_budget,
)


def test_history_respects_token_budget() -> None:
    messages = [
        SimpleNamespace(role="user", content="第一轮", token_count=100),
        SimpleNamespace(role="assistant", content="第一轮回答", token_count=100),
        SimpleNamespace(role="user", content="第二轮", token_count=100),
    ]

    selection = select_history_within_budget(
        messages,
        max_tokens=2 * (100 + MESSAGE_OVERHEAD_TOKENS),
    )

    assert [message["content"] for message in selection.messages] == [
        "第一轮回答",
        "第二轮",
    ]
    assert selection.omitted_count == 1
    assert selection.token_count == 208


def test_history_keeps_chronological_order() -> None:
    messages = [
        SimpleNamespace(role="user", content="第一轮", token_count=10),
        SimpleNamespace(role="assistant", content="第一轮回答", token_count=10),
        SimpleNamespace(role="user", content="第二轮", token_count=10),
        SimpleNamespace(role="assistant", content="第二轮回答", token_count=10),
    ]

    selection = select_history_within_budget(
        messages,
        max_tokens=1_000,
    )

    assert [message["content"] for message in selection.messages] == [
        "第一轮",
        "第一轮回答",
        "第二轮",
        "第二轮回答",
    ]
    assert selection.omitted_count == 0


def test_history_rejects_invalid_budget() -> None:
    with pytest.raises(
        ValueError,
        match="max_tokens 必须大于 0",
    ):
        select_history_within_budget([], max_tokens=0)


def test_history_builds_summary_for_omitted_messages() -> None:
    messages = [
        SimpleNamespace(
            role="user",
            content="工单 TKT-202611-001 一直没有处理",
            token_count=100,
        ),
        SimpleNamespace(
            role="assistant",
            content="请先确认工单状态。",
            token_count=100,
        ),
        SimpleNamespace(
            role="user",
            content="请继续处理",
            token_count=100,
        ),
    ]

    selection = select_history_within_budget(
        messages,
        max_tokens=100 + MESSAGE_OVERHEAD_TOKENS,
    )

    assert [item["content"] for item in selection.messages] == ["请继续处理"]
    assert selection.omitted_count == 2
    assert "TKT-202611-001" in selection.summary
    assert "工单 TKT-202611-001 一直没有处理" in selection.summary
    assert len(selection.summary) <= 1200
