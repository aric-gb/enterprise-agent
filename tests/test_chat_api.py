import json
from types import SimpleNamespace
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
from sqlalchemy import select

from app.api.dependencies import (
    get_chat_llm_client,
    get_knowledge_search,
)
from app.db.models import AgentTask, ChatSession, Employee, Ticket
from app.db.session import SessionLocal
from app.main import app
from app.services.knowledge_service import KnowledgeHit

client = TestClient(app)


def no_knowledge(
    db,
    query,
    *,
    top_k=3,
    minimum_similarity=0.5,
    allowed_access_levels=("internal",),
) -> list[KnowledgeHit]:
    return []


class FakeLLMClient:
    def __init__(self, responses: list) -> None:
        self.responses = responses
        self.calls: list[list[dict]] = []

    def complete(self, messages, *, tools=None, temperature=0.1):
        self.calls.append([dict(message) for message in messages])
        return self.responses.pop(0)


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


def test_chat_without_tool() -> None:
    fake_client = FakeLLMClient([final_response("你好，请问有什么可以帮你？")])

    app.dependency_overrides[get_chat_llm_client] = lambda: fake_client
    app.dependency_overrides[get_knowledge_search] = lambda: no_knowledge

    try:
        response = client.post(
            "/api/chat",
            json={"message": "你好"},
        )

        assert response.status_code == 200
        assert "你好" in response.json()["reply"]
        assert response.json()["ticket"] is None
        assert response.json()["tool_trace"] == []
        assert response.json()["sources"] == []

    finally:
        app.dependency_overrides.clear()


def test_chat_returns_queryable_observability_trace() -> None:
    fake_client = FakeLLMClient(
        [final_response("你好，请问有什么可以帮你？")]
    )

    app.dependency_overrides[get_chat_llm_client] = lambda: fake_client
    app.dependency_overrides[get_knowledge_search] = lambda: no_knowledge

    try:
        response = client.post(
            "/api/chat",
            json={"message": "你好"},
        )

        assert response.status_code == 200
        trace_id = response.json()["trace_id"]
        assert trace_id

        trace_response = client.get(
            f"/api/observability/traces/{trace_id}"
        )
        assert trace_response.status_code == 200

        trace = trace_response.json()
        assert trace["trace_id"] == trace_id
        assert trace["session_id"]
        assert trace["status"] == "success"
        assert trace["spans"]

        span_names = {span["name"] for span in trace["spans"]}
        assert "agent.chat" in span_names
        assert "agent.node.router" in span_names
        assert "agent.node.llm" in span_names

        for span in trace["spans"]:
            assert span["trace_id"] == trace_id
            assert span["span_id"]
            assert span["latency_ms"] >= 0
            assert span["status"] in {"success", "failed"}

    finally:
        app.dependency_overrides.clear()


def test_chat_stream_emits_live_span_events() -> None:
    fake_client = FakeLLMClient(
        [final_response("你好，请问有什么可以帮你？")]
    )

    app.dependency_overrides[get_chat_llm_client] = lambda: fake_client
    app.dependency_overrides[get_knowledge_search] = lambda: no_knowledge
    session_id = ""

    try:
        response = client.post(
            "/api/chat/stream",
            params={"stream_id": str(uuid4())},
            json={"message": "你好"},
        )

        assert response.status_code == 200
        events = [
            json.loads(line)
            for line in response.text.splitlines()
            if line.strip()
        ]
        assert events[0]["type"] == "trace_started"
        assert events[-1]["type"] == "completed"
        assert any(
            event["type"] == "span_started"
            for event in events
        )
        assert any(
            event["type"] == "span_finished"
            for event in events
        )

        root = events[0]["trace"]
        agent_started = next(
            event["span"]
            for event in events
            if event["type"] == "span_started"
            and event["span"]["name"] == "agent.chat"
        )
        assert agent_started["parent_span_id"] == root["span_id"]

        completed = events[-1]
        result = completed["response"]
        session_id = result["session_id"]
        assert result["trace_id"] == root["trace_id"]
        assert completed["trace"]["status"] == "success"

        span_types = {
            event["span"]["type"]
            for event in events
            if event["type"] in {"span_started", "span_finished"}
        }
        assert {"Agent", "Node"}.issubset(span_types)

    finally:
        app.dependency_overrides.clear()

        if session_id:
            with SessionLocal() as db:
                session = db.get(ChatSession, UUID(session_id))
                if session is not None:
                    db.delete(session)
                    db.commit()


def test_chat_stream_emits_failed_event_for_missing_session() -> None:
    fake_client = FakeLLMClient([])

    app.dependency_overrides[get_chat_llm_client] = lambda: fake_client
    app.dependency_overrides[get_knowledge_search] = lambda: no_knowledge

    try:
        response = client.post(
            "/api/chat/stream",
            params={"stream_id": str(uuid4())},
            json={
                "session_id": str(uuid4()),
                "message": "你好",
            },
        )

        assert response.status_code == 200
        events = [
            json.loads(line)
            for line in response.text.splitlines()
            if line.strip()
        ]
        assert events[-1]["type"] == "failed"
        assert events[-1]["status_code"] == 404
        assert all(
            not (
                event.get("type") == "span_finished"
                and event["span"]["name"] == "agent.chat"
            )
            for event in events
        )

    finally:
        app.dependency_overrides.clear()


def test_chat_creates_ticket() -> None:
    fake_client = FakeLLMClient(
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
                        '"title":"Chat API 集成测试",'
                        '"description":"验证自然语言创建工单闭环。",'
                        '"priority":"high"}'
                    ),
                )
            ),
            final_response("工单创建成功。"),
        ]
    )

    app.dependency_overrides[get_chat_llm_client] = lambda: fake_client
    app.dependency_overrides[get_knowledge_search] = lambda: no_knowledge

    ticket_no = ""

    try:
        with SessionLocal() as db:
            actor_employee_id = db.scalar(
                select(Employee.id).where(Employee.name == "张三")
            )
        assert actor_employee_id is not None

        response = client.post(
            "/api/chat",
            json={
                "message": "给张三创建一个高优先级工单",
                "actor_employee_id": actor_employee_id,
            },
        )

        assert response.status_code == 200

        body = response.json()
        assert body["reply"] == "工单创建成功。"
        assert body["ticket"] is not None
        assert body["ticket"]["status"] == "pending"
        assert body["ticket"]["priority"] == "high"
        assert body["sources"] == []

        ticket_no = body["ticket"]["ticket_no"]

        assert len(body["tool_trace"]) == 2
        assert body["tool_trace"][0]["tool_name"] == "get_employee"
        assert body["tool_trace"][1]["tool_name"] == "create_ticket"

    finally:
        app.dependency_overrides.clear()

        if ticket_no:
            with SessionLocal() as db:
                ticket = db.scalar(select(Ticket).where(Ticket.ticket_no == ticket_no))
                if ticket is not None:
                    db.delete(ticket)
                    db.commit()


def test_chat_returns_knowledge_sources() -> None:
    fake_client = FakeLLMClient([final_response("请检查动态验证码有效期和设备时间。")])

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

    app.dependency_overrides[get_chat_llm_client] = lambda: fake_client
    app.dependency_overrides[get_knowledge_search] = lambda: fake_knowledge

    try:
        response = client.post(
            "/api/chat",
            json={"message": "VPN 验证码失败怎么办？"},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["sources"] == [
            {
                "chunk_id": "kb-network-vpn-001:test",
                "doc_id": "kb-network-vpn-001",
                "title": "VPN 无法连接处理规范",
                "version": "1.0",
                "section_path": ("VPN 无法连接处理规范 > 4. 排查与处理流程"),
                "similarity": 0.82,
            }
        ]

    finally:
        app.dependency_overrides.clear()


def test_chat_persists_multi_turn_history() -> None:
    fake_client = FakeLLMClient(
        [
            final_response("第一轮：请先检查 VPN 客户端和账号状态。"),
            final_response("第二轮：账号锁定后需要先完成身份核验。"),
        ]
    )

    app.dependency_overrides[get_chat_llm_client] = lambda: fake_client
    app.dependency_overrides[get_knowledge_search] = lambda: no_knowledge

    session_id = ""

    try:
        first_response = client.post(
            "/api/chat",
            json={"message": "VPN 认证失败怎么办？"},
        )
        assert first_response.status_code == 200

        session_id = first_response.json()["session_id"]
        assert session_id

        second_response = client.post(
            "/api/chat",
            json={
                "session_id": session_id,
                "message": "那账号被锁定以后呢？",
            },
        )
        assert second_response.status_code == 200
        assert second_response.json()["session_id"] == session_id

        assert len(fake_client.calls) == 2

        second_call_messages = fake_client.calls[1]
        contents = [message["content"] for message in second_call_messages]

        assert "VPN 认证失败怎么办？" in contents
        assert "第一轮：请先检查 VPN 客户端和账号状态。" in contents
        assert "那账号被锁定以后呢？" in contents

    finally:
        app.dependency_overrides.clear()

        if session_id:
            with SessionLocal() as db:
                session = db.get(ChatSession, UUID(session_id))
                if session is not None:
                    db.delete(session)
                    db.commit()


def test_chat_routes_complex_task_and_returns_report() -> None:
    fake_client = FakeLLMClient([])

    def fake_knowledge(*args, **kwargs) -> list[KnowledgeHit]:
        return [
            KnowledgeHit(
                chunk_id="kb-network-vpn-001:complex",
                doc_id="kb-network-vpn-001",
                title="VPN 无法连接处理规范",
                version="1.0",
                section_path="VPN 无法连接处理规范 > 4. 排查与处理流程",
                content="检查网络和账号状态。",
                access_level="internal",
                similarity=0.8,
            )
        ]

    app.dependency_overrides[get_chat_llm_client] = lambda: fake_client
    app.dependency_overrides[get_knowledge_search] = lambda: fake_knowledge

    task_id = ""
    session_id = ""

    try:
        with SessionLocal() as db:
            actor_employee_id = db.scalar(
                select(Employee.id).where(Employee.name == "李伟")
            )
        assert actor_employee_id is not None

        response = client.post(
            "/api/chat",
            json={
                "message": (
                    "检查最近30天的 IT 故障工单，找出重复问题，"
                    "查询相关制度并生成故障分析报告"
                ),
                "actor_employee_id": actor_employee_id,
            },
        )

        assert response.status_code == 200
        body = response.json()
        task_id = body["task_id"]
        session_id = body["session_id"]

        assert body["task_status"] == "completed"
        assert len(body["task_plan"]["steps"]) == 5
        assert "# IT 故障分析报告" in body["reply"]
        assert "# IT 故障分析报告" in body["report_markdown"]
        assert body["task_verification"]["passed"] is True

        task_response = client.get(
            f"/api/tasks/{task_id}",
            params={"actor_employee_id": actor_employee_id},
        )
        assert task_response.status_code == 200
        assert len(task_response.json()["steps"]) == 5

    finally:
        app.dependency_overrides.clear()

        with SessionLocal() as db:
            if task_id:
                task = db.get(AgentTask, UUID(task_id))
                if task is not None:
                    db.delete(task)
                    db.commit()

            if session_id:
                session = db.get(ChatSession, UUID(session_id))
                if session is not None:
                    db.delete(session)
                    db.commit()
