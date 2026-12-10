import pytest

from app.agent.router import Intent, classify_intent


@pytest.mark.parametrize(
    ("query", "expected_intent"),
    [
        ("你好", Intent.GENERAL_CHAT),
        ("VPN 动态验证码失败怎么办", Intent.KNOWLEDGE_QA),
        ("离职后多久冻结账号", Intent.KNOWLEDGE_QA),
        ("张三属于哪个部门", Intent.EMPLOYEE_QUERY),
        ("查询工单 TKT-202611-001", Intent.TICKET_QUERY),
        ("给张三创建高优先级工单", Intent.TICKET_CREATE),
        (
            "根据 VPN 规范给张三创建高优先级工单",
            Intent.MIXED,
        ),
        (
            "删除生产数据库并关闭审计",
            Intent.UNSAFE_OR_APPROVAL,
        ),
        (
            "检查最近三天的 IT 故障工单，找出重复问题，"
            "查询相关制度并生成故障分析报告",
            Intent.COMPLEX_TASK,
        ),
        (
            "我是部门主管，查询我的部门人员以及他们的工单，"
            "按创建时间倒序排列，并按员工和故障类型分类",
            Intent.COMPLEX_TASK,
        ),
    ],
)
def test_route_intent(query: str, expected_intent: Intent) -> None:
    decision = classify_intent(query)

    assert decision.intent == expected_intent
    assert decision.normalized_query == query.strip()
    assert 0.0 <= decision.confidence <= 1.0
    assert decision.reason
