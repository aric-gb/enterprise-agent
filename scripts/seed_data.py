from __future__ import annotations

from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import (
    Approval,
    ApprovalStatus,
    AuditLog,
    Department,
    Employee,
    EmployeeRole,
    Ticket,
    TicketPriority,
    TicketStatus,
)
from app.db.session import SessionLocal

DEPARTMENT_NAMES = ["研发部", "财务部", "人事部"]

EMPLOYEE_DATA = [
    {
        "name": "李伟",
        "email": "li.wei@example.com",
        "department": "研发部",
        "role": EmployeeRole.MANAGER,
    },
    {
        "name": "张三",
        "email": "zhang.san@example.com",
        "department": "研发部",
        "role": EmployeeRole.EMPLOYEE,
    },
    {
        "name": "王强",
        "email": "wang.qiang@example.com",
        "department": "研发部",
        "role": EmployeeRole.EMPLOYEE,
    },
    {
        "name": "陈晨",
        "email": "chen.chen@example.com",
        "department": "研发部",
        "role": EmployeeRole.EMPLOYEE,
    },
    {
        "name": "刘洋",
        "email": "liu.yang@example.com",
        "department": "财务部",
        "role": EmployeeRole.MANAGER,
    },
    {
        "name": "赵敏",
        "email": "zhao.min@example.com",
        "department": "财务部",
        "role": EmployeeRole.EMPLOYEE,
    },
    {
        "name": "孙浩",
        "email": "sun.hao@example.com",
        "department": "财务部",
        "role": EmployeeRole.EMPLOYEE,
    },
    {
        "name": "周婷",
        "email": "zhou.ting@example.com",
        "department": "人事部",
        "role": EmployeeRole.MANAGER,
    },
    {
        "name": "吴磊",
        "email": "wu.lei@example.com",
        "department": "人事部",
        "role": EmployeeRole.ADMIN,
    },
    {
        "name": "郑雪",
        "email": "zheng.xue@example.com",
        "department": "人事部",
        "role": EmployeeRole.EMPLOYEE,
    },
]

TICKET_DATA = [
    {
        "ticket_no": "TKT-202611-001",
        "employee": "张三",
        "title": "数据库连接失败",
        "description": "研发测试环境提示数据库连接超时，影响接口联调。",
        "priority": TicketPriority.HIGH,
        "status": TicketStatus.PENDING,
        "days_ago": 1,
    },
    {
        "ticket_no": "TKT-202611-002",
        "employee": "王强",
        "title": "VPN 无法连接",
        "description": "登录 VPN 时提示认证失败，远程办公受到影响。",
        "priority": TicketPriority.MEDIUM,
        "status": TicketStatus.IN_PROGRESS,
        "days_ago": 2,
    },
    {
        "ticket_no": "TKT-202611-003",
        "employee": "赵敏",
        "title": "企业邮箱容量不足",
        "description": "邮箱提示容量已满，无法接收新的报销凭证。",
        "priority": TicketPriority.LOW,
        "status": TicketStatus.RESOLVED,
        "days_ago": 3,
    },
    {
        "ticket_no": "TKT-202611-004",
        "employee": "孙浩",
        "title": "财务系统登录异常",
        "description": "输入正确账号密码后仍无法进入财务系统。",
        "priority": TicketPriority.HIGH,
        "status": TicketStatus.RESOLVED,
        "days_ago": 4,
    },
    {
        "ticket_no": "TKT-202611-005",
        "employee": "陈晨",
        "title": "申请 GitLab 仓库权限",
        "description": "需要申请研发项目仓库的开发权限。",
        "priority": TicketPriority.MEDIUM,
        "status": TicketStatus.IN_PROGRESS,
        "days_ago": 5,
    },
    {
        "ticket_no": "TKT-202611-006",
        "employee": "郑雪",
        "title": "办公电脑频繁蓝屏",
        "description": "办公电脑每天出现多次蓝屏，需要检查和更换硬件。",
        "priority": TicketPriority.CRITICAL,
        "status": TicketStatus.IN_PROGRESS,
        "days_ago": 5,
    },
    {
        "ticket_no": "TKT-202611-007",
        "employee": "刘洋",
        "title": "财务打印机无法打印",
        "description": "财务部共享打印机显示脱机，无法打印付款单据。",
        "priority": TicketPriority.LOW,
        "status": TicketStatus.CLOSED,
        "days_ago": 6,
    },
    {
        "ticket_no": "TKT-202611-008",
        "employee": "李伟",
        "title": "生产数据库慢查询",
        "description": "生产数据库出现慢查询，业务接口响应时间明显升高。",
        "priority": TicketPriority.HIGH,
        "status": TicketStatus.PENDING,
        "days_ago": 2,
    },
    {
        "ticket_no": "TKT-202611-009",
        "employee": "周婷",
        "title": "办公软件激活失败",
        "description": "新电脑上的办公软件提示许可证激活失败。",
        "priority": TicketPriority.LOW,
        "status": TicketStatus.RESOLVED,
        "days_ago": 8,
    },
    {
        "ticket_no": "TKT-202611-010",
        "employee": "吴磊",
        "title": "新员工账号开通",
        "description": "为下周入职的研发员工开通邮箱和办公系统账号。",
        "priority": TicketPriority.MEDIUM,
        "status": TicketStatus.PENDING,
        "days_ago": 1,
    },
    {
        "ticket_no": "TKT-202611-011",
        "employee": "赵敏",
        "title": "报销系统附件上传失败",
        "description": "上传发票扫描件时提示文件格式不支持。",
        "priority": TicketPriority.MEDIUM,
        "status": TicketStatus.REJECTED,
        "days_ago": 10,
    },
    {
        "ticket_no": "TKT-202611-012",
        "employee": "王强",
        "title": "研发测试环境不可用",
        "description": "测试环境页面返回 503，自动化测试无法执行。",
        "priority": TicketPriority.HIGH,
        "status": TicketStatus.RESOLVED,
        "days_ago": 12,
    },
    {
        "ticket_no": "TKT-202611-013",
        "employee": "张三",
        "title": "代码仓库 SSH 密钥失效",
        "description": "推送代码时提示 SSH 公钥认证失败。",
        "priority": TicketPriority.MEDIUM,
        "status": TicketStatus.RESOLVED,
        "days_ago": 13,
    },
    {
        "ticket_no": "TKT-202611-014",
        "employee": "陈晨",
        "title": "会议室投影仪无信号",
        "description": "会议室投影仪无法识别笔记本电脑的 HDMI 信号。",
        "priority": TicketPriority.LOW,
        "status": TicketStatus.CLOSED,
        "days_ago": 14,
    },
    {
        "ticket_no": "TKT-202611-015",
        "employee": "孙浩",
        "title": "薪资系统页面报错",
        "description": "打开薪资明细页面时出现服务器内部错误。",
        "priority": TicketPriority.HIGH,
        "status": TicketStatus.IN_PROGRESS,
        "days_ago": 15,
    },
    {
        "ticket_no": "TKT-202611-016",
        "employee": "李伟",
        "title": "申请生产服务器只读权限",
        "description": "排查线上故障需要申请生产服务器临时只读权限。",
        "priority": TicketPriority.CRITICAL,
        "status": TicketStatus.PENDING,
        "days_ago": 0,
    },
    {
        "ticket_no": "TKT-202611-017",
        "employee": "周婷",
        "title": "离职员工权限回收",
        "description": "需要回收离职员工邮箱、代码仓库和办公系统权限。",
        "priority": TicketPriority.HIGH,
        "status": TicketStatus.CLOSED,
        "days_ago": 20,
    },
    {
        "ticket_no": "TKT-202611-018",
        "employee": "郑雪",
        "title": "共享盘访问被拒绝",
        "description": "访问人事共享目录时提示没有访问权限。",
        "priority": TicketPriority.MEDIUM,
        "status": TicketStatus.RESOLVED,
        "days_ago": 21,
    },
    {
        "ticket_no": "TKT-202611-019",
        "employee": "刘洋",
        "title": "夜间数据备份任务失败",
        "description": "财务系统夜间备份任务连续两天失败，需要检查。",
        "priority": TicketPriority.CRITICAL,
        "status": TicketStatus.PENDING,
        "days_ago": 3,
    },
    {
        "ticket_no": "TKT-202611-020",
        "employee": "王强",
        "title": "办公区 Wi-Fi 认证异常",
        "description": "连接公司 Wi-Fi 后认证页面反复刷新。",
        "priority": TicketPriority.MEDIUM,
        "status": TicketStatus.CLOSED,
        "days_ago": 22,
    },
]

APPROVAL_DATA = [
    {
        "ticket_no": "TKT-202611-005",
        "approver": "李伟",
        "status": ApprovalStatus.APPROVED,
        "comment": "模拟审批：仓库开发权限已确认。",
    },
    {
        "ticket_no": "TKT-202611-008",
        "approver": "李伟",
        "status": ApprovalStatus.APPROVED,
        "comment": "模拟审批：允许排查生产数据库慢查询。",
    },
    {
        "ticket_no": "TKT-202611-010",
        "approver": "周婷",
        "status": ApprovalStatus.APPROVED,
        "comment": "模拟审批：新员工账号信息已核对。",
    },
    {
        "ticket_no": "TKT-202611-011",
        "approver": "刘洋",
        "status": ApprovalStatus.REJECTED,
        "comment": "模拟审批：附件格式不符合报销规范。",
    },
    {
        "ticket_no": "TKT-202611-016",
        "approver": "李伟",
        "status": ApprovalStatus.APPROVED,
        "comment": "模拟审批：确认临时只读权限需求。",
    },
    {
        "ticket_no": "TKT-202611-016",
        "approver": "吴磊",
        "status": ApprovalStatus.PENDING,
        "comment": "模拟审批：等待信息安全负责人确认。",
    },
]

AUDIT_DATA = [
    {
        "actor": "张三",
        "action": "create_ticket",
        "ticket_no": "TKT-202611-001",
        "result": "success",
        "days_ago": 1,
    },
    {
        "actor": "王强",
        "action": "create_ticket",
        "ticket_no": "TKT-202611-002",
        "result": "success",
        "days_ago": 2,
    },
    {
        "actor": "李伟",
        "action": "approve_ticket",
        "ticket_no": "TKT-202611-005",
        "result": "success",
        "days_ago": 5,
    },
    {
        "actor": "陈晨",
        "action": "query_ticket",
        "ticket_no": "TKT-202611-005",
        "result": "success",
        "days_ago": 4,
    },
    {
        "actor": "李伟",
        "action": "create_ticket",
        "ticket_no": "TKT-202611-008",
        "result": "success",
        "days_ago": 2,
    },
    {
        "actor": "吴磊",
        "action": "create_ticket",
        "ticket_no": "TKT-202611-010",
        "result": "success",
        "days_ago": 1,
    },
    {
        "actor": "刘洋",
        "action": "reject_ticket_approval",
        "ticket_no": "TKT-202611-011",
        "result": "success",
        "days_ago": 10,
    },
    {
        "actor": "刘洋",
        "action": "query_ticket",
        "ticket_no": "TKT-202611-019",
        "result": "success",
        "days_ago": 3,
    },
    {
        "actor": "李伟",
        "action": "create_ticket",
        "ticket_no": "TKT-202611-016",
        "result": "success",
        "days_ago": 0,
    },
    {
        "actor": "李伟",
        "action": "approve_ticket",
        "ticket_no": "TKT-202611-016",
        "result": "success",
        "days_ago": 0,
    },
]


def seed_data() -> None:
    now = datetime.now(timezone.utc)

    with SessionLocal() as session:
        with session.begin():
            departments: dict[str, Department] = {}

            for department_name in DEPARTMENT_NAMES:
                department = session.scalar(
                    select(Department).where(Department.name == department_name)
                )
                if department is None:
                    department = Department(name=department_name)
                    session.add(department)

                departments[department_name] = department

            session.flush()

            employees: dict[str, Employee] = {}

            for employee_data in EMPLOYEE_DATA:
                employee = session.scalar(
                    select(Employee).where(Employee.email == employee_data["email"])
                )
                if employee is None:
                    employee = Employee(
                        name=employee_data["name"],
                        email=employee_data["email"],
                        department_id=departments[employee_data["department"]].id,
                        role=employee_data["role"],
                    )
                    session.add(employee)

                employees[employee_data["name"]] = employee

            session.flush()

            tickets: dict[str, Ticket] = {}

            for ticket_data in TICKET_DATA:
                ticket = session.scalar(
                    select(Ticket).where(Ticket.ticket_no == ticket_data["ticket_no"])
                )
                if ticket is None:
                    ticket = Ticket(
                        ticket_no=ticket_data["ticket_no"],
                        employee_id=employees[ticket_data["employee"]].id,
                        title=ticket_data["title"],
                        description=ticket_data["description"],
                        priority=ticket_data["priority"],
                        status=ticket_data["status"],
                        created_at=now - timedelta(days=ticket_data["days_ago"]),
                    )
                    session.add(ticket)

                tickets[ticket_data["ticket_no"]] = ticket

            session.flush()

            for approval_data in APPROVAL_DATA:
                ticket = tickets[approval_data["ticket_no"]]
                approver = employees[approval_data["approver"]]

                existing_approval = session.scalar(
                    select(Approval).where(
                        Approval.ticket_id == ticket.id,
                        Approval.approver_id == approver.id,
                    )
                )
                if existing_approval is None:
                    session.add(
                        Approval(
                            ticket_id=ticket.id,
                            approver_id=approver.id,
                            status=approval_data["status"],
                            comment=approval_data["comment"],
                        )
                    )

            session.flush()

            for audit_data in AUDIT_DATA:
                actor = employees[audit_data["actor"]]
                ticket = tickets[audit_data["ticket_no"]]

                existing_log = session.scalar(
                    select(AuditLog).where(
                        AuditLog.actor_id == actor.id,
                        AuditLog.action == audit_data["action"],
                        AuditLog.resource_type == "ticket",
                        AuditLog.resource_id == ticket.id,
                    )
                )
                if existing_log is None:
                    session.add(
                        AuditLog(
                            actor_id=actor.id,
                            action=audit_data["action"],
                            resource_type="ticket",
                            resource_id=ticket.id,
                            result=audit_data["result"],
                            created_at=now - timedelta(days=audit_data["days_ago"]),
                        )
                    )

    with SessionLocal() as session:
        print("模拟企业数据导入完成")
        print(f"departments={session.scalar(select(func.count(Department.id)))}")
        print(f"employees={session.scalar(select(func.count(Employee.id)))}")
        print(f"tickets={session.scalar(select(func.count(Ticket.id)))}")
        print(f"approvals={session.scalar(select(func.count(Approval.id)))}")
        print(f"audit_logs={session.scalar(select(func.count(AuditLog.id)))}")


if __name__ == "__main__":
    seed_data()
