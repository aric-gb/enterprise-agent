from app.agent.query_rewrite import (
    is_contextual_follow_up,
    rewrite_follow_up_query,
)


def test_follow_up_uses_previous_user_question() -> None:
    history = [
        {
            "role": "user",
            "content": "VPN 认证失败怎么办？",
        },
        {
            "role": "assistant",
            "content": "请先检查 VPN 客户端和账号状态。",
        },
    ]

    rewritten = rewrite_follow_up_query(
        "那账号被锁定以后呢？",
        history,
    )

    assert "VPN 认证失败怎么办" in rewritten
    assert "账号被锁定以后呢" in rewritten


def test_standalone_question_is_not_rewritten() -> None:
    history = [
        {
            "role": "user",
            "content": "VPN 认证失败怎么办？",
        }
    ]

    query = "GitLab 权限申请需要谁审批？"
    rewritten = rewrite_follow_up_query(query, history)

    assert rewritten == query


def test_short_follow_up_with_reference_marker_is_detected() -> None:
    assert is_contextual_follow_up("它需要谁审批呢？")
    assert is_contextual_follow_up("还有备份频率呢？")
    assert not is_contextual_follow_up("备份频率是多少？")
