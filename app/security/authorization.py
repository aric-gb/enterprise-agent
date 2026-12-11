from __future__ import annotations

from app.db.models import Employee, EmployeeRole, Ticket


def employee_can_access_ticket(
    actor: Employee,
    ticket: Ticket,
) -> bool:
    if actor.role == EmployeeRole.ADMIN:
        return True
    if actor.role == EmployeeRole.MANAGER:
        return ticket.employee.department_id == actor.department_id
    return ticket.employee_id == actor.id
