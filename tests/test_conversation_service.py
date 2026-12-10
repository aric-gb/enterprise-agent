from types import SimpleNamespace

import pytest

from app.db.models import ChatMessage, ChatSession
from app.db.session import SessionLocal
from app.services.conversation_service import (
    MESSAGE_OVERHEAD_TOKENS,
    build_history_summary,
    calculate_dynamic_history_budget,
    load_history,
    select_history_within_budget,
)


class FakeSummaryClient:
    def __init__(
        self,
        content: str | None = None,
        error: Exception | None = None,
    ) -> None:
        self.content = content
        self.error = error
        self.calls: list[dict] = []

    def complete(
        self,
        messages,
        *,
        tools=None,
        temperature=0.1,
        max_tokens=None,
    ):
        self.calls.append(
            {
                "messages": messages,
                "tools": tools,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        if self.error is not None:
            raise self.error
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=self.content)
                )
            ]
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


def test_dynamic_history_budget_uses_window_and_current_overhead() -> None:
    normal = calculate_dynamic_history_budget(
        current_message="你好",
        context_window_tokens=32_768,
        output_reserve_tokens=2_048,
        safety_reserve_tokens=1_024,
        fixed_context_tokens=700,
    )
    medium_window = calculate_dynamic_history_budget(
        current_message="你好",
        context_window_tokens=24_000,
        output_reserve_tokens=2_048,
        safety_reserve_tokens=1_024,
        fixed_context_tokens=700,
    )
    with_large_summary = calculate_dynamic_history_budget(
        current_message="你好",
        existing_summary="重要历史事实" * 1_000,
        context_window_tokens=24_000,
        output_reserve_tokens=2_048,
        safety_reserve_tokens=1_024,
        fixed_context_tokens=700,
    )

    assert 3_000 < normal <= 10_000
    assert with_large_summary < medium_window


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
    assert len(selection.summary) <= 900


def test_llm_history_summary_preserves_ticket_and_tool_trace() -> None:
    client = FakeSummaryClient(
        content="用户要求继续处理工单，当前仍待确认。"
    )
    summary = build_history_summary(
        [
            {
                "role": "user",
                "content": "工单 TKT-202611-001 一直没有处理",
            },
            {
                "role": "assistant",
                "content": "查询工单状态。",
                "tool_trace": [
                    {
                        "tool_name": "get_ticket",
                        "result": {
                            "success": True,
                            "ticket": {"status": "pending"},
                        },
                    }
                ],
            },
        ],
        client,
        max_tokens=123,
    )

    assert summary.startswith("历史对话长期记忆：")
    assert "TKT-202611-001" in summary
    assert "当前仍待确认" in summary
    assert client.calls[0]["max_tokens"] == 123
    assert client.calls[0]["temperature"] == 0.0
    assert "get_ticket" in client.calls[0]["messages"][1]["content"]


def test_llm_history_summary_merges_previous_memory() -> None:
    client = FakeSummaryClient(
        content=(
            "【目标与约束】继续处理 VPN 故障。\n"
            "【已确认事实】账号已完成身份核验。\n"
            "【未解决问题】等待工单处理。\n"
            "【工单与实体】TKT-202611-002"
        )
    )
    summary = build_history_summary(
        [
            {
                "role": "user",
                "content": "继续处理 TKT-202611-002",
            }
        ],
        client,
        previous_summary=(
            "历史对话长期记忆：\n"
            "涉及工单：TKT-202611-001\n"
            "用户目标：解决 VPN 故障。"
        ),
    )

    prompt = client.calls[0]["messages"][1]["content"]
    assert "TKT-202611-001" in prompt
    assert "TKT-202611-002" in prompt
    assert "【目标与约束】" in summary
    assert "TKT-202611-001" in summary
    assert "TKT-202611-002" in summary


def test_llm_history_summary_falls_back_when_model_fails() -> None:
    client = FakeSummaryClient(error=RuntimeError("summary unavailable"))
    summary = build_history_summary(
        [
            {
                "role": "user",
                "content": "请继续处理 TKT-202611-001",
            }
        ],
        client,
    )

    assert summary.startswith("历史对话压缩摘要：")
    assert "TKT-202611-001" in summary


def test_load_history_updates_rolling_summary_once_per_threshold() -> None:
    client = FakeSummaryClient(
        content=(
            "【目标与约束】继续排查 VPN。\n"
            "【已确认事实】当前账号正常。\n"
            "【未解决问题】等待二次验证。\n"
            "【工单与实体】TKT-202611-003"
        )
    )

    with SessionLocal() as db:
        session = ChatSession()
        db.add(session)
        db.flush()

        for index in range(12):
            db.add(
                ChatMessage(
                    session_id=session.id,
                    role="user" if index % 2 == 0 else "assistant",
                    content=f"第{index}轮：" + ("历史内容" * 200),
                    token_count=400,
                )
            )
        db.commit()

        try:
            first = load_history(
                db,
                session,
                max_tokens=800,
                summary_trigger_tokens=300,
                summary_client=client,
            )

            assert first.summary_updated is True
            assert first.summarized_message_count > 0
            assert first.history_token_budget == 800
            assert session.summary_until_message_id is not None
            assert "TKT-202611-003" in first.summary
            assert len(client.calls) == 1

            cursor = session.summary_until_message_id
            second = load_history(
                db,
                session,
                max_tokens=800,
                summary_trigger_tokens=300,
                summary_client=client,
            )

            assert second.summary_updated is False
            assert session.summary_until_message_id == cursor
            assert len(client.calls) == 1
        finally:
            db.rollback()
            db.delete(session)
            db.commit()
