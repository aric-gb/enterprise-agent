from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.db.models import (
    Employee,
    EmployeeRole,
    Ticket,
    TicketPriority,
    TicketStatus,
)
from app.services.employee_service import get_employee_by_name


class EmployeeNotFoundError(LookupError):
    pass


class TicketPermissionError(PermissionError):
    pass


class TicketApprovalRequiredError(PermissionError):
    pass


@dataclass(frozen=True)
class TicketCreationResult:
    ticket: Ticket
    deduplicated: bool


def create_ticket(
    db: Session,
    *,
    actor_employee_id: int | None,
    employee_name: str,
    title: str,
    description: str,
    priority: TicketPriority,
) -> TicketCreationResult:
    now = datetime.now(timezone.utc)

    try:
        employee = get_employee_by_name(db, employee_name)

        if employee is None:
            raise EmployeeNotFoundError(f"员工 {employee_name} 不存在")

        if actor_employee_id is None:
            raise TicketPermissionError("缺少当前登录员工身份，禁止创建工单")

        actor = db.get(Employee, actor_employee_id)

        if actor is None:
            raise TicketPermissionError("当前登录员工不存在")

        if actor.role == EmployeeRole.EMPLOYEE:
            if actor.id != employee.id:
                raise TicketPermissionError("普通员工只能为自己创建工单")
        elif actor.role == EmployeeRole.MANAGER:
            if actor.department_id != employee.department_id:
                raise TicketPermissionError("部门主管只能为本部门员工创建工单")

        if (
            priority == TicketPriority.CRITICAL
            and actor.role == EmployeeRole.EMPLOYEE
        ):
            raise TicketApprovalRequiredError(
                "Critical 工单属于敏感操作，需要部门主管或管理员确认"
            )

        existing_ticket = db.scalar(
            select(Ticket)
            .options(joinedload(Ticket.employee).joinedload(Employee.department))
            .where(
                Ticket.employee_id == employee.id,
                Ticket.title == title,
                Ticket.description == description,
                Ticket.priority == priority,
                Ticket.status.in_(
                    [
                        TicketStatus.PENDING,
                        TicketStatus.IN_PROGRESS,
                    ]
                ),
                Ticket.created_at >= now - timedelta(minutes=10),
            )
            .order_by(Ticket.created_at.desc())
            .limit(1)
        )

        if existing_ticket is not None:
            return TicketCreationResult(
                ticket=existing_ticket,
                deduplicated=True,
            )

        ticket = Ticket(
            ticket_no=f"PENDING-{uuid4().hex}",
            employee_id=employee.id,
            title=title,
            description=description,
            priority=priority,
            status=TicketStatus.PENDING,
        )
        db.add(ticket)
        db.flush()

        ticket.ticket_no = f"TKT-{now:%Y%m%d}-{ticket.id:06d}"

        db.commit()
        db.refresh(ticket)

        return TicketCreationResult(
            ticket=ticket,
            deduplicated=False,
        )

    except Exception:
        db.rollback()
        raise


def get_ticket_by_no(
    db: Session,
    ticket_no: str,
) -> Ticket | None:
    return db.scalar(
        select(Ticket)
        .options(joinedload(Ticket.employee).joinedload(Employee.department))
        .where(Ticket.ticket_no == ticket_no)
    )
