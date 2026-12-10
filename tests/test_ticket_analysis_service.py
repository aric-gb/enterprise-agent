from sqlalchemy import select

from app.db.models import Employee
from app.db.session import SessionLocal
from app.services.ticket_analysis_service import (
    aggregate_tickets,
    classify_ticket,
    detect_recurring_issues,
    list_department_employees,
    list_recent_tickets,
)


def test_database_keyword_takes_precedence_over_connection_timeout() -> None:
    category = classify_ticket(
        "数据库连接失败",
        "研发测试环境数据库连接超时",
    )

    assert category == "数据库与数据"


def test_aggregate_and_detect_recurring_issues() -> None:
    tickets = [
        {
            "ticket_no": "TKT-1",
            "title": "VPN 无法连接",
            "description": "认证失败",
            "category": "网络与远程接入",
            "priority": "high",
            "status": "pending",
        },
        {
            "ticket_no": "TKT-2",
            "title": "远程接入认证失败",
            "description": "VPN 登录失败",
            "category": "网络与远程接入",
            "priority": "medium",
            "status": "in_progress",
        },
        {
            "ticket_no": "TKT-3",
            "title": "邮箱容量已满",
            "description": "无法收信",
            "category": "邮箱与协作",
            "priority": "low",
            "status": "resolved",
        },
    ]

    aggregation = aggregate_tickets(tickets)
    recurring = detect_recurring_issues(
        aggregation["categories"],
        threshold=2,
    )

    assert aggregation["ticket_count"] == 3
    assert aggregation["categories"][0]["category"] == "网络与远程接入"
    assert aggregation["categories"][0]["count"] == 2
    assert len(recurring) == 1
    assert recurring[0]["category"] == "网络与远程接入"


def test_ticket_analysis_respects_employee_scope() -> None:
    with SessionLocal() as db:
        employee_id = db.scalar(
            select(Employee.id).where(Employee.name == "张三")
        )
        assert employee_id is not None

        result = list_recent_tickets(
            db,
            actor_employee_id=employee_id,
            days=30,
        )

    assert result["scope"] == "self"
    assert all(
        ticket["employee_id"] == employee_id
        for ticket in result["tickets"]
    )


def test_manager_ticket_analysis_is_department_scoped() -> None:
    with SessionLocal() as db:
        manager_id = db.scalar(
            select(Employee.id).where(Employee.name == "李伟")
        )
        assert manager_id is not None

        result = list_recent_tickets(
            db,
            actor_employee_id=manager_id,
            days=30,
        )

    assert result["scope"] == "department"
    assert all(
        ticket["department"] == "研发部"
        for ticket in result["tickets"]
    )


def test_manager_can_list_department_employees_and_filter_tickets() -> None:
    with SessionLocal() as db:
        manager_id = db.scalar(
            select(Employee.id).where(Employee.name == "李伟")
        )
        assert manager_id is not None

        employees = list_department_employees(
            db,
            actor_employee_id=manager_id,
        )
        result = list_recent_tickets(
            db,
            actor_employee_id=manager_id,
            days=30,
            employee_ids=employees["employee_ids"],
            sort_by="created_at",
            sort_order="desc",
        )

    assert employees["scope"] == "department"
    assert employees["department"] == "研发部"
    assert len(employees["employees"]) >= 4
    assert result["filters"]["sort_by"] == "created_at"
    assert result["filters"]["sort_order"] == "desc"
    assert all(
        ticket["employee_id"] in employees["employee_ids"]
        for ticket in result["tickets"]
    )


def test_aggregate_groups_by_employee_and_category() -> None:
    tickets = [
        {
            "ticket_no": "TKT-1",
            "employee_id": 2,
            "employee_name": "张三",
            "department": "研发部",
            "title": "数据库连接失败",
            "description": "连接超时",
            "category": "数据库与数据",
            "priority": "high",
            "status": "pending",
        }
    ]

    result = aggregate_tickets(
        tickets,
        group_by=["employee", "category"],
        employees=[
            {"employee_id": 2, "name": "张三"},
            {"employee_id": 3, "name": "王强"},
        ],
    )

    assert result["group_by"] == ["employee", "category"]
    assert any(
        group["group_values"]["employee"] == "张三"
        and group["group_values"]["category"] == "数据库与数据"
        and group["count"] == 1
        for group in result["groups"]
    )
    assert any(
        group["group_values"]["employee"] == "王强"
        and group["count"] == 0
        for group in result["groups"]
    )

