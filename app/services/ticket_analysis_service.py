from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.db.models import (
    Employee,
    EmployeeRole,
    Ticket,
    TicketPriority,
    TicketStatus,
)


class TicketAnalysisPermissionError(PermissionError):
    """当前员工无权执行该范围内的工单分析。"""


CATEGORY_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "数据库与数据",
        (
            "数据库",
            "连接池",
            "慢查询",
            "备份",
            "数据恢复",
            "数据缺失",
        ),
    ),
    (
        "生产与服务器",
        ("生产", "服务器", "发布", "故障切换"),
    ),
    (
        "网络与远程接入",
        ("vpn", "网络", "wi-fi", "wifi", "dns", "远程接入", "连接超时"),
    ),
    (
        "邮箱与协作",
        ("邮箱", "邮件", "共享邮箱", "邮箱容量"),
    ),
    (
        "账号与权限",
        ("密码", "账号", "权限", "gitlab", "ssh", "离职", "入职"),
    ),
    (
        "办公终端",
        ("电脑", "蓝屏", "打印机", "投影仪", "显示器", "扩展坞", "软件"),
    ),
    (
        "业务应用",
        ("财务", "薪资", "报销", "人事", "业务系统", "页面报错"),
    ),
)

PRIORITY_ORDER = {
    TicketPriority.LOW: 0,
    TicketPriority.MEDIUM: 1,
    TicketPriority.HIGH: 2,
    TicketPriority.CRITICAL: 3,
}


def classify_ticket(title: str, description: str) -> str:
    text = f"{title} {description}".lower()

    for category, keywords in CATEGORY_RULES:
        if any(keyword in text for keyword in keywords):
            return category

    return "其他"


def _serialize_ticket(ticket: Ticket) -> dict[str, Any]:
    return {
        "ticket_no": ticket.ticket_no,
        "employee_id": ticket.employee_id,
        "employee_name": ticket.employee.name,
        "department": ticket.employee.department.name,
        "title": ticket.title,
        "description": ticket.description,
        "priority": ticket.priority.value,
        "status": ticket.status.value,
        "category": classify_ticket(ticket.title, ticket.description),
        "created_at": ticket.created_at.isoformat(),
    }


def list_recent_tickets(
    db: Session,
    *,
    actor_employee_id: int | None,
    days: int = 3,
    employee_ids: list[int] | None = None,
    statuses: list[str] | None = None,
    priorities: list[str] | None = None,
    sort_by: str = "created_at",
    sort_order: str = "desc",
    limit: int = 100,
) -> dict[str, Any]:
    if actor_employee_id is None:
        raise TicketAnalysisPermissionError("缺少当前登录员工身份")

    if not 1 <= days <= 90:
        raise ValueError("分析天数必须在 1 到 90 之间")

    if sort_by not in {
        "created_at",
        "priority",
        "status",
        "employee",
        "category",
    }:
        raise ValueError("不支持的工单排序字段")

    if sort_order not in {"asc", "desc"}:
        raise ValueError("排序方向必须是 asc 或 desc")

    if not 1 <= limit <= 500:
        raise ValueError("limit 必须在 1 到 500 之间")

    actor = db.get(Employee, actor_employee_id)

    if actor is None:
        raise TicketAnalysisPermissionError("当前登录员工不存在")

    period_end = datetime.now(timezone.utc)
    period_start = period_end - timedelta(days=days)

    statement = (
        select(Ticket)
        .options(
            joinedload(Ticket.employee).joinedload(Employee.department)
        )
        .where(
            Ticket.created_at >= period_start,
            Ticket.created_at <= period_end,
        )
        .order_by(Ticket.created_at.desc())
    )

    if actor.role == EmployeeRole.EMPLOYEE:
        if employee_ids and set(employee_ids) - {actor.id}:
            raise TicketAnalysisPermissionError(
                "普通员工只能查询自己的工单"
            )
        statement = statement.where(Ticket.employee_id == actor.id)
        scope = "self"
    elif actor.role == EmployeeRole.MANAGER:
        allowed_employee_ids = set(
            db.scalars(
                select(Employee.id).where(
                    Employee.department_id == actor.department_id
                )
            ).all()
        )
        if employee_ids and not set(employee_ids).issubset(
            allowed_employee_ids
        ):
            raise TicketAnalysisPermissionError(
                "部门主管只能查询本部门员工的工单"
            )
        statement = statement.join(Ticket.employee).where(
            Employee.department_id == actor.department_id
        )
        scope = "department"
    else:
        scope = "all"

    if employee_ids:
        statement = statement.where(
            Ticket.employee_id.in_(employee_ids)
        )

    if statuses:
        status_values = [TicketStatus(value) for value in statuses]
        statement = statement.where(
            Ticket.status.in_(status_values)
        )

    if priorities:
        priority_values = [
            TicketPriority(value) for value in priorities
        ]
        statement = statement.where(
            Ticket.priority.in_(priority_values)
        )

    tickets = list(db.scalars(statement).unique().all())
    serialized_tickets = [
        _serialize_ticket(ticket)
        for ticket in tickets
    ]
    reverse = sort_order == "desc"

    if sort_by == "created_at":
        serialized_tickets.sort(
            key=lambda ticket: str(ticket["created_at"]),
            reverse=reverse,
        )
    elif sort_by == "priority":
        serialized_tickets.sort(
            key=lambda ticket: PRIORITY_ORDER[
                TicketPriority(ticket["priority"])
            ],
            reverse=reverse,
        )
    elif sort_by == "employee":
        serialized_tickets.sort(
            key=lambda ticket: str(ticket["employee_name"]),
            reverse=reverse,
        )
    else:
        serialized_tickets.sort(
            key=lambda ticket: str(ticket[sort_by]),
            reverse=reverse,
        )

    serialized_tickets = serialized_tickets[:limit]

    return {
        "days": days,
        "period_start": period_start.isoformat(),
        "period_end": period_end.isoformat(),
        "scope": scope,
        "filters": {
            "employee_ids": employee_ids or [],
            "statuses": statuses or [],
            "priorities": priorities or [],
            "sort_by": sort_by,
            "sort_order": sort_order,
            "limit": limit,
        },
        "ticket_count": len(serialized_tickets),
        "tickets": serialized_tickets,
    }


def list_department_employees(
    db: Session,
    *,
    actor_employee_id: int | None,
) -> dict[str, Any]:
    if actor_employee_id is None:
        raise TicketAnalysisPermissionError("缺少当前登录员工身份")

    actor = db.get(Employee, actor_employee_id)

    if actor is None:
        raise TicketAnalysisPermissionError("当前登录员工不存在")

    statement = (
        select(Employee)
        .options(joinedload(Employee.department))
        .order_by(Employee.id)
    )

    if actor.role == EmployeeRole.EMPLOYEE:
        statement = statement.where(Employee.id == actor.id)
        scope = "self"
    elif actor.role == EmployeeRole.MANAGER:
        statement = statement.where(
            Employee.department_id == actor.department_id
        )
        scope = "department"
    else:
        scope = "all"

    employees = list(db.scalars(statement).all())

    return {
        "scope": scope,
        "department": actor.department.name,
        "employee_ids": [employee.id for employee in employees],
        "employees": [
            {
                "employee_id": employee.id,
                "name": employee.name,
                "department": employee.department.name,
                "role": employee.role.value,
            }
            for employee in employees
        ],
    }


def aggregate_tickets(
    tickets: list[dict[str, Any]],
    *,
    group_by: list[str] | None = None,
    employees: list[dict[str, Any]] | None = None,
    sort_by: str = "count",
    sort_order: str = "desc",
) -> dict[str, Any]:
    group_by = group_by or ["category"]
    allowed_group_fields = {
        "employee",
        "category",
        "status",
        "priority",
        "department",
    }

    if not set(group_by).issubset(allowed_group_fields):
        raise ValueError("聚合字段包含不支持的值")

    if sort_order not in {"asc", "desc"}:
        raise ValueError("排序方向必须是 asc 或 desc")

    categories: dict[str, dict[str, Any]] = {}
    groups: dict[tuple[Any, ...], dict[str, Any]] = {}
    statuses: dict[str, int] = {}
    priorities: dict[str, int] = {}

    for ticket in tickets:
        category = str(ticket["category"])
        bucket = categories.setdefault(
            category,
            {
                "category": category,
                "count": 0,
                "ticket_nos": [],
                "sample_titles": [],
                "max_priority": "low",
            },
        )
        bucket["count"] += 1
        bucket["ticket_nos"].append(ticket["ticket_no"])

        if ticket["title"] not in bucket["sample_titles"]:
            bucket["sample_titles"].append(ticket["title"])

        current_priority = TicketPriority(bucket["max_priority"])
        ticket_priority = TicketPriority(ticket["priority"])
        if PRIORITY_ORDER[ticket_priority] > PRIORITY_ORDER[current_priority]:
            bucket["max_priority"] = ticket_priority.value

        statuses[ticket["status"]] = statuses.get(ticket["status"], 0) + 1
        priorities[ticket["priority"]] = (
            priorities.get(ticket["priority"], 0) + 1
        )

        group_values = {
            "employee": str(ticket.get("employee_name", "未分配")),
            "category": category,
            "status": str(ticket.get("status", "")),
            "priority": str(ticket.get("priority", "")),
            "department": str(ticket.get("department", "")),
        }
        group_key = tuple(
            group_values[field]
            for field in group_by
        )
        group = groups.setdefault(
            group_key,
            {
                "group_values": {
                    field: group_values[field]
                    for field in group_by
                },
                "count": 0,
                "ticket_nos": [],
                "sample_titles": [],
                "max_priority": "low",
            },
        )
        group["count"] += 1
        group["ticket_nos"].append(ticket["ticket_no"])

        if ticket["title"] not in group["sample_titles"]:
            group["sample_titles"].append(ticket["title"])

        current_priority = TicketPriority(group["max_priority"])
        ticket_priority = TicketPriority(ticket["priority"])
        if PRIORITY_ORDER[ticket_priority] > PRIORITY_ORDER[current_priority]:
            group["max_priority"] = ticket_priority.value

    category_rows = sorted(
        categories.values(),
        key=lambda item: (-int(item["count"]), str(item["category"])),
    )

    for row in category_rows:
        row["sample_titles"] = row["sample_titles"][:3]

    group_rows = list(groups.values())
    for row in group_rows:
        row["sample_titles"] = row["sample_titles"][:3]

    if "employee" in group_by and employees:
        employees_with_tickets = {
            str(row["group_values"].get("employee", ""))
            for row in group_rows
        }

        for employee in employees:
            if employee["name"] in employees_with_tickets:
                continue

            group_values = {
                field: (
                    employee["name"]
                    if field == "employee"
                    else "未分配"
                )
                for field in group_by
            }
            group_rows.append(
                {
                    "group_values": group_values,
                    "count": 0,
                    "ticket_nos": [],
                    "sample_titles": [],
                    "max_priority": "low",
                }
            )

    reverse = sort_order == "desc"
    if sort_by == "count":
        group_rows.sort(
            key=lambda row: int(row["count"]),
            reverse=reverse,
        )
    elif sort_by == "max_priority":
        group_rows.sort(
            key=lambda row: PRIORITY_ORDER[
                TicketPriority(row["max_priority"])
            ],
            reverse=reverse,
        )
    elif sort_by in allowed_group_fields:
        group_rows.sort(
            key=lambda row: str(
                row["group_values"].get(sort_by, "")
            ),
            reverse=reverse,
        )
    else:
        raise ValueError("不支持的聚合排序字段")

    return {
        "ticket_count": len(tickets),
        "group_by": group_by,
        "groups": group_rows,
        "categories": category_rows,
        "status_counts": statuses,
        "priority_counts": priorities,
    }


def detect_recurring_issues(
    categories: list[dict[str, Any]],
    *,
    threshold: int = 2,
) -> list[dict[str, Any]]:
    if threshold < 2:
        raise ValueError("重复问题阈值必须至少为 2")

    recurring: list[dict[str, Any]] = []

    for category in categories:
        if category["category"] == "其他":
            continue

        if int(category["count"]) < threshold:
            continue

        recurring.append(
            {
                "issue_id": f"issue-{len(recurring) + 1}",
                "category": category["category"],
                "count": category["count"],
                "ticket_nos": category["ticket_nos"],
                "sample_titles": category["sample_titles"],
                "max_priority": category["max_priority"],
            }
        )

    return recurring

