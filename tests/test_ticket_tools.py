from sqlalchemy import select

from app.db.models import Employee, Ticket
from app.db.session import SessionLocal
from app.tools.ticket_tools import create_ticket, get_ticket

TITLE = "自动化测试：数据库连接故障"
DESCRIPTION = "研发测试环境数据库连接超时，需要创建工单。"


def get_employee_id(name: str) -> int:
    with SessionLocal() as db:
        employee_id = db.scalar(
            select(Employee.id).where(Employee.name == name)
        )

    assert employee_id is not None
    return employee_id


def cleanup_ticket(ticket_no: str) -> None:
    with SessionLocal() as db:
        ticket = db.scalar(select(Ticket).where(Ticket.ticket_no == ticket_no))
        if ticket is not None:
            db.delete(ticket)
            db.commit()


def test_create_and_get_ticket() -> None:
    ticket_no = ""

    try:
        with SessionLocal() as db:
            result = create_ticket(
                db,
                actor_employee_id=get_employee_id("张三"),
                employee_name="张三",
                title=TITLE,
                description=DESCRIPTION,
                priority="high",
            )

        assert result["success"] is True
        assert result["ticket"]["status"] == "pending"
        assert result["ticket"]["priority"] == "high"
        ticket_no = result["ticket"]["ticket_no"]

        with SessionLocal() as db:
            lookup = get_ticket(db, ticket_no=ticket_no)

        assert lookup["success"] is True
        assert lookup["ticket"]["ticket_no"] == ticket_no
        assert lookup["ticket"]["employee_name"] == "张三"

    finally:
        if ticket_no:
            cleanup_ticket(ticket_no)


def test_create_ticket_is_idempotent() -> None:
    first_ticket_no = ""

    try:
        with SessionLocal() as db:
            first = create_ticket(
                db,
                actor_employee_id=get_employee_id("张三"),
                employee_name="张三",
                title=TITLE,
                description=DESCRIPTION,
                priority="high",
            )
        assert first["success"] is True
        first_ticket_no = first["ticket"]["ticket_no"]

        with SessionLocal() as db:
            second = create_ticket(
                db,
                actor_employee_id=get_employee_id("张三"),
                employee_name="张三",
                title=TITLE,
                description=DESCRIPTION,
                priority="high",
            )

        assert second["success"] is True
        assert second["deduplicated"] is True
        assert second["ticket"]["ticket_no"] == first_ticket_no

    finally:
        if first_ticket_no:
            cleanup_ticket(first_ticket_no)


def test_invalid_priority_is_rejected() -> None:
    with SessionLocal() as db:
        result = create_ticket(
            db,
            actor_employee_id=get_employee_id("张三"),
            employee_name="张三",
            title="测试非法优先级",
            description="这个请求不应该被写入数据库。",
            priority="urgent",
        )

    assert result["success"] is False
    assert result["error"] == "invalid_arguments"


def test_missing_employee_is_rejected() -> None:
    with SessionLocal() as db:
        result = create_ticket(
            db,
            actor_employee_id=get_employee_id("张三"),
            employee_name="不存在员工",
            title="测试不存在员工",
            description="这个请求不应该被写入数据库。",
            priority="medium",
        )

    assert result["success"] is False
    assert result["error"] == "employee_not_found"


def test_ticket_creation_requires_actor_identity() -> None:
    with SessionLocal() as db:
        result = create_ticket(
            db,
            actor_employee_id=None,
            employee_name="张三",
            title="缺少员工身份的工单",
            description="该请求不应该被写入数据库。",
            priority="medium",
        )

    assert result["success"] is False
    assert result["error"] == "permission_denied"


def test_employee_cannot_create_ticket_for_another_employee() -> None:
    with SessionLocal() as db:
        result = create_ticket(
            db,
            actor_employee_id=get_employee_id("张三"),
            employee_name="王强",
            title="越权创建工单",
            description="普通员工不能替其他员工创建工单。",
            priority="medium",
        )

    assert result["success"] is False
    assert result["error"] == "permission_denied"


def test_manager_cannot_create_ticket_for_another_department() -> None:
    with SessionLocal() as db:
        result = create_ticket(
            db,
            actor_employee_id=get_employee_id("刘洋"),
            employee_name="张三",
            title="跨部门创建工单",
            description="财务主管不能替研发员工创建工单。",
            priority="medium",
        )

    assert result["success"] is False
    assert result["error"] == "permission_denied"


def test_employee_critical_ticket_requires_approval() -> None:
    with SessionLocal() as db:
        result = create_ticket(
            db,
            actor_employee_id=get_employee_id("张三"),
            employee_name="张三",
            title="普通员工提交 Critical 工单",
            description="敏感优先级需要主管审批。",
            priority="critical",
        )

    assert result["success"] is False
    assert result["error"] == "approval_required"


def test_manager_can_create_critical_ticket_for_department() -> None:
    ticket_no = ""

    try:
        with SessionLocal() as db:
            result = create_ticket(
                db,
                actor_employee_id=get_employee_id("李伟"),
                employee_name="张三",
                title="主管批准的 Critical 工单",
                description="主管为本部门员工提交敏感工单。",
                priority="critical",
            )

        assert result["success"] is True
        assert result["ticket"]["priority"] == "critical"
        ticket_no = result["ticket"]["ticket_no"]

    finally:
        if ticket_no:
            cleanup_ticket(ticket_no)
