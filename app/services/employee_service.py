# Service 是业务逻辑层，专门负责“如何查员工”。Agent 工具以后只调用它，不直接拼 SQL。

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.db.models import Employee


def get_employee_by_name(
    db: Session,
    employee_name: str,
) -> Employee | None:
    normalized_name = employee_name.strip()

    employees = db.scalars(
        select(Employee)
        .options(joinedload(Employee.department))
        .where(Employee.name == normalized_name)
        .order_by(Employee.id)
    ).all()

    if len(employees) > 1:
        raise ValueError("存在多个同名员工，当前姓名不足以唯一确定员工")

    return employees[0] if employees else None


def get_employee_by_id(
    db: Session,
    employee_id: int,
) -> Employee | None:
    return db.scalar(
        select(Employee)
        .options(joinedload(Employee.department))
        .where(Employee.id == employee_id)
    )


# 一次查询全部员工并预加载部门，Streamlit 不需要逐个调用 /api/employees/{id}。
def list_employees(db: Session) -> list[Employee]:
    return list(
        db.scalars(
            select(Employee)
            .options(joinedload(Employee.department))
            .order_by(Employee.id)
        ).all()
    )
