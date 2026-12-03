from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.schemas.ticket import (
    TicketCreateApiInput,
    TicketInfo,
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

router = APIRouter(
    prefix="/api/tickets",
    tags=["tickets"],
)


def ticket_to_info(ticket) -> TicketInfo:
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


@router.post(
    "",
    response_model=TicketInfo,
    status_code=status.HTTP_201_CREATED,
)
def create_ticket_api(
    payload: TicketCreateApiInput,
    db: Session = Depends(get_db),
) -> TicketInfo:
    try:
        result = create_ticket_service(
            db,
            actor_employee_id=payload.actor_employee_id,
            employee_name=payload.employee_name,
            title=payload.title,
            description=payload.description,
            priority=payload.priority,
        )
    except EmployeeNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except TicketApprovalRequiredError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc
    except TicketPermissionError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="数据库暂时不可用",
        ) from exc

    return ticket_to_info(result.ticket)


@router.get("/{ticket_no}", response_model=TicketInfo)
def get_ticket_api(
    ticket_no: str,
    db: Session = Depends(get_db),
) -> TicketInfo:
    ticket = get_ticket_by_no(db, ticket_no)

    if ticket is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="工单不存在",
        )

    return ticket_to_info(ticket)
