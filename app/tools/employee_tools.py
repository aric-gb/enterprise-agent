# 这个工具成功和失败都返回结构化结果，没有直接抛数据库异常。
# 后续模型拿到失败结果时，就不会把失败描述成成功。
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.schemas.employee import EmployeeInfo, EmployeeLookupInput
from app.services.employee_service import get_employee_by_name


def get_employee(
    db: Session,
    employee_name: str,
) -> dict:
    """根据员工姓名查询员工编号、部门和角色。"""

    try:
        request = EmployeeLookupInput(employee_name=employee_name)
    except ValidationError as exc:
        return {
            "success": False,
            "error": "invalid_arguments",
            "message": "员工姓名参数不合法",
            "details": exc.errors(include_url=False),
        }

    try:
        employee = get_employee_by_name(db, request.employee_name)
    except ValueError as exc:
        return {
            "success": False,
            "error": "ambiguous_employee_name",
            "message": str(exc),
        }

    if employee is None:
        return {
            "success": False,
            "error": "employee_not_found",
            "message": f"员工 {request.employee_name} 不存在",
        }

    employee_info = EmployeeInfo(
        employee_id=employee.id,
        name=employee.name,
        email=employee.email,
        department=employee.department.name,
        role=employee.role,
    )

    return {
        "success": True,
        "employee": employee_info.model_dump(mode="json"),
    }
