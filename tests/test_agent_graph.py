from types import SimpleNamespace

from sqlalchemy import select

from app.agent.graph import run_agent
from app.agent.nodes import INVALID_LLM_RESPONSE_MESSAGE
from app.db.models import Employee, Ticket
from app.db.session import SessionLocal
from app.observability import get_trace_detail
from app.services.knowledge_service import KnowledgeHit


class FakeLLMClient:
    def __init__(self, responses: list) -> None:
        self.responses = responses
        self.calls: list[list[dict]] = []

    def complete(self, messages, *, tools=None, temperature=0.1):
        self.calls.append([dict(message) for message in messages])
        return self.responses.pop(0)


def no_knowledge(
    db,
    query,
    *,
    top_k=3,
    minimum_similarity=0.5,
    allowed_access_levels=("internal",),
) -> list[KnowledgeHit]:
    return []


def tool_response(*calls):
    tool_calls = [
        SimpleNamespace(
            id=call_id,
            function=SimpleNamespace(
                name=name,
                arguments=arguments,
            ),
        )
        for call_id, name, arguments in calls
    ]

    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=None,
                    tool_calls=tool_calls,
                )
            )
        ]
    )


def final_response(content: str):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=content,
                    tool_calls=None,
                )
            )
        ]
    )


def test_plain_chat_does_not_call_tool() -> None:
    client = FakeLLMClient([final_response("你好，请问有什么可以帮你？")])

    with SessionLocal() as db:
        result = run_agent(
            client,
            db,
            "你好",
            knowledge_retriever=no_knowledge,
        )

    assert result.final_reply == "你好，请问有什么可以帮你？"
    assert result.tool_trace == []


def test_agent_queries_employee() -> None:
    client = FakeLLMClient(
        [
            tool_response(
                (
                    "call_employee",
                    "get_employee",
                    '{"employee_name":"张三"}',
                )
            ),
            final_response("张三属于研发部，角色是普通员工。"),
        ]
    )

    with SessionLocal() as db:
        result = run_agent(
            client,
            db,
            "张三属于哪个部门？",
            knowledge_retriever=no_knowledge,
        )

    assert len(result.tool_trace) == 1
    assert result.tool_trace[0]["tool_name"] == "get_employee"
    assert result.tool_trace[0]["result"]["success"] is True


def test_agent_creates_ticket_through_graph() -> None:
    client = FakeLLMClient(
        [
            tool_response(
                (
                    "call_employee",
                    "get_employee",
                    '{"employee_name":"张三"}',
                )
            ),
            tool_response(
                (
                    "call_ticket",
                    "create_ticket",
                    (
                        '{"employee_name":"张三",'
                        '"title":"Agent 集成测试工单",'
                        '"description":"验证 LangGraph 工具路由。",'
                        '"priority":"high"}'
                    ),
                )
            ),
            final_response("工单已经创建。"),
        ]
    )

    ticket_no = ""

    try:
        with SessionLocal() as db:
            actor_employee_id = db.scalar(
                select(Employee.id).where(Employee.name == "张三")
            )
            assert actor_employee_id is not None
            result = run_agent(
                client,
                db,
                "给张三创建一个高优先级工单",
                knowledge_retriever=no_knowledge,
                actor_employee_id=actor_employee_id,
            )

        assert len(result.tool_trace) == 2
        assert result.tool_trace[1]["tool_name"] == "create_ticket"
        assert result.tool_trace[1]["result"]["success"] is True

        ticket_no = result.tool_trace[1]["result"]["ticket"]["ticket_no"]

    finally:
        if ticket_no:
            with SessionLocal() as db:
                ticket = db.scalar(select(Ticket).where(Ticket.ticket_no == ticket_no))
                if ticket is not None:
                    db.delete(ticket)
                    db.commit()


def test_agent_injects_knowledge_context() -> None:
    client = FakeLLMClient([final_response("请先检查验证码有效期和设备时间。")])

    def fake_knowledge(*args, **kwargs) -> list[KnowledgeHit]:
        return [
            KnowledgeHit(
                chunk_id="kb-network-vpn-001:test",
                doc_id="kb-network-vpn-001",
                title="VPN 无法连接处理规范",
                version="1.0",
                section_path="VPN 无法连接处理规范 > 4. 排查与处理流程",
                content="检查动态验证码有效期和设备时间。",
                access_level="internal",
                similarity=0.82,
            )
        ]

    with SessionLocal() as db:
        result = run_agent(
            client,
            db,
            "VPN 验证码失败怎么办？",
            knowledge_retriever=fake_knowledge,
        )

    assert len(result.knowledge_hits) == 1
    assert result.knowledge_hits[0]["doc_id"] == "kb-network-vpn-001"
    assert "doc_id=kb-network-vpn-001" in client.calls[0][0]["content"]
    assert "检查动态验证码有效期" in client.calls[0][0]["content"]


def test_follow_up_query_is_rewritten_before_routing() -> None:
    retriever_calls: list[str] = []

    def tracking_retriever(db, query, **kwargs):
        retriever_calls.append(query)
        return []

    client = FakeLLMClient(
        [final_response("账号锁定后需要先完成身份核验。")]
    )

    with SessionLocal() as db:
        result = run_agent(
            client,
            db,
            "那账号被锁定以后呢？",
            knowledge_retriever=tracking_retriever,
            conversation_history=[
                {
                    "role": "user",
                    "content": "VPN 认证失败怎么办？",
                },
                {
                    "role": "assistant",
                    "content": "请先检查客户端和账号状态。",
                },
            ],
        )

    assert result.intent == "knowledge_qa"
    assert len(retriever_calls) == 1
    assert "VPN 认证失败怎么办" in retriever_calls[0]
    assert "账号被锁定以后呢" in retriever_calls[0]


def test_general_chat_skips_knowledge_retrieval() -> None:
    retriever_calls: list[str] = []

    def tracking_retriever(db, query, **kwargs):
        retriever_calls.append(query)
        return []

    client = FakeLLMClient([final_response("你好，有什么可以帮你？")])

    with SessionLocal() as db:
        result = run_agent(
            client,
            db,
            "你好",
            knowledge_retriever=tracking_retriever,
        )

    assert result.intent == "general_chat"
    assert retriever_calls == []


def test_knowledge_question_calls_retriever_once() -> None:
    retriever_calls: list[str] = []

    def tracking_retriever(db, query, **kwargs):
        retriever_calls.append(query)
        return []

    client = FakeLLMClient([final_response("知识库中没有找到相关处理规范。")])

    with SessionLocal() as db:
        result = run_agent(
            client,
            db,
            "VPN 动态验证码失败怎么办",
            knowledge_retriever=tracking_retriever,
        )

    assert result.intent == "knowledge_qa"
    assert retriever_calls == ["VPN 动态验证码失败怎么办"]


def test_repeated_identical_tool_call_stops_execution() -> None:
    repeated_call = (
        "call_employee",
        "get_employee",
        '{"employee_name":"张三"}',
    )
    client = FakeLLMClient(
        [
            tool_response(repeated_call),
            tool_response(repeated_call),
            tool_response(repeated_call),
        ]
    )

    with SessionLocal() as db:
        result = run_agent(
            client,
            db,
            "查询张三的部门和角色",
            knowledge_retriever=no_knowledge,
        )

    assert result.termination_reason == "repeated_tool_call"
    assert "重复的工具调用" in result.final_reply
    assert len(result.tool_trace) == 3
    assert result.tool_trace[-1]["result"]["error"] == "repeated_tool_call"


def test_tool_round_limit_stops_execution() -> None:
    client = FakeLLMClient(
        [
            tool_response(
                (
                    f"call_{index}",
                    "get_employee",
                    f'{{"employee_name":"{name}"}}',
                )
            )
            for index, name in enumerate(
                ["张三", "王强", "陈晨", "李伟", "刘洋"],
                start=1,
            )
        ]
    )

    with SessionLocal() as db:
        result = run_agent(
            client,
            db,
            "查询张三的部门和角色",
            knowledge_retriever=no_knowledge,
        )

    assert result.termination_reason == "tool_round_limit"
    assert "工具执行次数上限" in result.final_reply
    assert len(result.tool_trace) == 4


def test_invalid_tool_arguments_are_returned_to_model() -> None:
    client = FakeLLMClient(
        [
            tool_response(
                (
                    "call_bad_arguments",
                    "get_employee",
                    "not-json",
                )
            ),
            final_response("工具参数格式错误，请重新提供员工姓名。"),
        ]
    )

    with SessionLocal() as db:
        result = run_agent(
            client,
            db,
            "查询张三的部门和角色",
            knowledge_retriever=no_knowledge,
        )

    assert result.termination_reason == ""
    assert result.tool_trace[0]["result"]["error"] == "invalid_tool_arguments"
    assert result.final_reply == "工具参数格式错误，请重新提供员工姓名。"

    trace = get_trace_detail(result.trace_id)
    assert trace is not None
    tool_span = next(
        span
        for span in trace["spans"]
        if span["name"] == "tool.get_employee"
    )
    assert tool_span["status"] == "failed"
    assert tool_span["error"] == "工具参数不是合法 JSON"
    assert tool_span["node_name"] == "executor"


def test_invalid_llm_response_uses_safe_fallback() -> None:
    malformed_message = SimpleNamespace(
        content=None,
        tool_calls=[
            SimpleNamespace(
                id="",
                function=None,
            )
        ],
    )
    client = FakeLLMClient(
        [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(message=malformed_message)
                ]
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(message=malformed_message)
                ]
            ),
        ]
    )

    with SessionLocal() as db:
        result = run_agent(
            client,
            db,
            "你好",
            knowledge_retriever=no_knowledge,
        )

    assert result.termination_reason == "invalid_llm_response"
    assert result.final_reply == INVALID_LLM_RESPONSE_MESSAGE
    assert result.tool_trace == []
    assert len(client.calls) == 2
