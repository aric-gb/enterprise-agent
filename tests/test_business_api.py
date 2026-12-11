from fastapi.testclient import TestClient
from sqlalchemy import select

from app.db.models import Employee, Ticket
from app.db.session import SessionLocal
from app.main import app

client = TestClient(app)


def get_employee_id(name: str) -> int:
    with SessionLocal() as db:
        employee_id = db.scalar(
            select(Employee.id).where(Employee.name == name)
        )

    assert employee_id is not None
    return employee_id


def test_get_employee_by_id() -> None:
    response = client.get("/api/employees/1")

    assert response.status_code == 200
    assert response.json()["employee_id"] == 1
    assert response.json()["name"] == "李伟"
    assert response.json()["department"] == "研发部"


def test_get_missing_employee() -> None:
    response = client.get("/api/employees/999999")

    assert response.status_code == 404
    assert response.json()["detail"] == "员工不存在"


def test_create_and_query_ticket() -> None:
    ticket_no = ""

    try:
        response = client.post(
            "/api/tickets",
            json={
                "actor_employee_id": get_employee_id("张三"),
                "employee_name": "张三",
                "title": "API 集成测试工单",
                "description": "验证 REST API 真实写入数据库。",
                "priority": "high",
            },
        )

        assert response.status_code == 201
        ticket_no = response.json()["ticket_no"]
        assert ticket_no.startswith("TKT-")
        assert response.json()["status"] == "pending"

        lookup = client.get(f"/api/tickets/{ticket_no}")
        assert lookup.status_code == 200
        assert lookup.json()["ticket_no"] == ticket_no
        assert lookup.json()["employee_name"] == "张三"

    finally:
        if ticket_no:
            with SessionLocal() as db:
                ticket = db.scalar(select(Ticket).where(Ticket.ticket_no == ticket_no))
                if ticket is not None:
                    db.delete(ticket)
                    db.commit()


def test_invalid_priority_returns_422() -> None:
    response = client.post(
        "/api/tickets",
        json={
            "actor_employee_id": get_employee_id("张三"),
            "employee_name": "张三",
            "title": "非法优先级测试",
            "description": "请求应在进入业务层前被拒绝。",
            "priority": "urgent",
        },
    )

    assert response.status_code == 422


def test_create_ticket_api_requires_actor_identity() -> None:
    response = client.post(
        "/api/tickets",
        json={
            "employee_name": "张三",
            "title": "缺少请求人身份",
            "description": "该请求不应被接受。",
            "priority": "medium",
        },
    )

    assert response.status_code == 401


def test_create_ticket_api_rejects_cross_employee_request() -> None:
    response = client.post(
        "/api/tickets",
        json={
            "actor_employee_id": get_employee_id("张三"),
            "employee_name": "王强",
            "title": "越权 API 工单",
            "description": "普通员工不能替另一名员工提交工单。",
            "priority": "medium",
        },
    )

    assert response.status_code == 403


def test_create_critical_ticket_api_requires_approval() -> None:
    response = client.post(
        "/api/tickets",
        json={
            "actor_employee_id": get_employee_id("张三"),
            "employee_name": "张三",
            "title": "普通员工提交 Critical 工单",
            "description": "敏感优先级需要主管或管理员确认。",
            "priority": "critical",
        },
    )

    assert response.status_code == 403


def test_list_employees() -> None:
    response = client.get("/api/employees")

    assert response.status_code == 200
    assert len(response.json()) == 10
    assert response.json()[0]["name"] == "李伟"
