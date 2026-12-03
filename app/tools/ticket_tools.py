from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.schemas.ticket import (
    TicketCreateInput,
    TicketInfo,
    TicketLookupInput,
)
from app.services.ticket_service import (
    EmployeeNotFoundError,
    TicketApprovalRequiredError,
    TicketPermissionError,
    get_ticket_by_no,
)
from app.services.ticket_service import (
    create_ticket as create_ticket_service,
)


def _ticket_to_info(ticket) -> TicketInfo:
    return TicketInfo(
        ticket_no=ticket.ticket_no,
        employee_id=ticket.employee_id,
        employee_name=ticket.employee.name,
        department=ticket.employee.department.name,
        title=ticket.title,
        description=ticket.description,
        priority=ticket.priority,
        status=ticket.status,
        created_at=ticket.created_at,
    )


def create_ticket(
    db: Session,
    *,
    actor_employee_id: int | None,
    employee_name: str,
    title: str,
    description: str,
    priority: str,
) -> dict:
    """为指定员工创建 IT 服务工单并写入 PostgreSQL。"""

    try:
        request = TicketCreateInput(
            employee_name=employee_name,
            title=title,
            description=description,
            priority=priority,
        )
    except ValidationError as exc:
        return {
            "success": False,
            "error": "invalid_arguments",
            "message": "工单参数不合法",
            "details": exc.errors(include_url=False),
        }

    try:
        result = create_ticket_service(
            db,
            actor_employee_id=actor_employee_id,
            employee_name=request.employee_name,
            title=request.title,
            description=request.description,
            priority=request.priority,
        )
    except EmployeeNotFoundError as exc:
        return {
            "success": False,
            "error": "employee_not_found",
            "message": str(exc),
        }
    except TicketApprovalRequiredError as exc:
        return {
            "success": False,
            "error": "approval_required",
            "message": str(exc),
        }
    except TicketPermissionError as exc:
        return {
            "success": False,
            "error": "permission_denied",
            "message": str(exc),
        }
    except ValueError as exc:
        return {
            "success": False,
            "error": "ambiguous_employee_name",
            "message": str(exc),
        }
    except Exception:
        return {
            "success": False,
            "error": "database_error",
            "message": "工单写入失败，请稍后重试",
        }

    return {
        "success": True,
        "deduplicated": result.deduplicated,
        "ticket": _ticket_to_info(result.ticket).model_dump(mode="json"),
    }


def get_ticket(
    db: Session,
    *,
    ticket_no: str,
) -> dict:
    """根据工单编号查询工单、员工和部门信息。"""

    try:
        request = TicketLookupInput(ticket_no=ticket_no)
    except ValidationError as exc:
        return {
            "success": False,
            "error": "invalid_arguments",
            "message": "工单编号参数不合法",
            "details": exc.errors(include_url=False),
        }

    ticket = get_ticket_by_no(db, request.ticket_no)

    if ticket is None:
        return {
            "success": False,
            "error": "ticket_not_found",
            "message": f"工单 {request.ticket_no} 不存在",
        }

    return {
        "success": True,
        "ticket": _ticket_to_info(ticket).model_dump(mode="json"),
    }
