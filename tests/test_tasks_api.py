import json
from types import SimpleNamespace
from uuid import UUID

from fastapi.testclient import TestClient
from sqlalchemy import select

from app.agent.task_planner import build_default_task_plan
from app.api.dependencies import get_chat_llm_client, get_knowledge_search
from app.db.models import AgentTask, Employee
from app.db.session import SessionLocal
from app.main import app
from app.services.knowledge_service import KnowledgeHit

client = TestClient(app)


class FakePlannerClient:
    def complete(self, messages, *, tools=None, temperature=0.1):
        plan = build_default_task_plan(
            "检查最近30天的 IT 故障工单，找出重复问题，"
            "查询制度并生成分析报告"
        )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(
                            plan.model_dump(mode="json"),
                            ensure_ascii=False,
                        )
                    )
                )
            ]
        )


def fake_knowledge(*args, **kwargs) -> list[KnowledgeHit]:
    return [
        KnowledgeHit(
            chunk_id="kb-network-vpn-001:test",
            doc_id="kb-network-vpn-001",
            title="VPN 无法连接处理规范",
            version="1.0",
            section_path="VPN 无法连接处理规范 > 4. 排查与处理流程",
            content="检查网络和账号状态。",
            access_level="internal",
            similarity=0.8,
        )
    ]


def get_manager_id() -> int:
    with SessionLocal() as db:
        manager_id = db.scalar(
            select(Employee.id).where(Employee.name == "李伟")
        )
    assert manager_id is not None
    return manager_id


def test_task_api_create_progress_and_report() -> None:
    app.dependency_overrides[get_chat_llm_client] = FakePlannerClient
    app.dependency_overrides[get_knowledge_search] = lambda: fake_knowledge
    task_id = ""

    try:
        response = client.post(
            "/api/tasks",
            json={
                "objective": (
                    "检查最近30天的 IT 故障工单，找出重复问题，"
                    "查询制度并生成分析报告"
                ),
                "actor_employee_id": get_manager_id(),
            },
        )
        assert response.status_code == 201
        body = response.json()
        task_id = body["task_id"]
        assert body["status"] == "completed"
        assert len(body["steps"]) == 5

        progress = client.get(
            f"/api/tasks/{task_id}",
            params={"actor_employee_id": get_manager_id()},
        )
        assert progress.status_code == 200
        assert progress.json()["status"] == "completed"

        report = client.get(
            f"/api/tasks/{task_id}/report",
            params={"actor_employee_id": get_manager_id()},
        )
        assert report.status_code == 200
        assert "# IT 故障分析报告" in report.json()["report_markdown"]

    finally:
        app.dependency_overrides.clear()

        if task_id:
            with SessionLocal() as db:
                task = db.get(AgentTask, UUID(task_id))
                if task is not None:
                    db.delete(task)
                    db.commit()
