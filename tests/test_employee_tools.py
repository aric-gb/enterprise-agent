from app.tools.employee_tools import get_employee

from app.db.session import SessionLocal


def test_get_existing_employee() -> None:
    with SessionLocal() as db:
        result = get_employee(db, "张三")

    assert result["success"] is True
    assert result["employee"]["name"] == "张三"
    assert result["employee"]["department"] == "研发部"
    assert result["employee"]["role"] == "employee"


def test_get_missing_employee() -> None:
    with SessionLocal() as db:
        result = get_employee(db, "不存在的员工")

    assert result["success"] is False
    assert result["error"] == "employee_not_found"
