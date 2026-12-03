# 从fastapi框架导入需要的组件
# APIRouter：路由管理器，用来拆分接口，避免全部写在主app里
# Depends：依赖注入，用来注入数据库会话、权限校验等依赖
# HTTPException：主动抛出HTTP异常，返回指定状态码和提示信息
# status：内置HTTP状态码常量，可读性更好
from fastapi import APIRouter, Depends, HTTPException, status

# 导入sqlalchemy的会话对象，数据库操作都基于Session
from sqlalchemy.orm import Session

# 导入获取数据库会话的依赖函数，每次请求拿到一个db会话
from app.db.session import get_db

# 导入Pydantic响应模型，用来规范接口返回数据结构、自动校验
from app.schemas.employee import EmployeeInfo

# 导入业务服务层函数：根据员工id查询员工数据
# from app.services.employee_service import get_employee_by_id
from app.services.employee_service import (
    get_employee_by_id,
    list_employees,
)

# 创建路由实例
# prefix：该路由下所有接口统一前缀，访问时自动拼接 /api/employees
# tags：接口分组标签，在Swagger文档里用来归类接口
router = APIRouter(
    prefix="/api/employees",
    tags=["employees"],
)


# 定义GET接口，路径参数{employee_id}代表员工编号
# response_model：指定返回数据使用EmployeeInfo模型，自动过滤字段、生成文档
@router.get("/{employee_id}", response_model=EmployeeInfo)
def get_employee_api(
    # 路径参数：员工id，自动校验为int类型
    employee_id: int,
    # 依赖注入：请求进来自动调用get_db获取数据库session，请求结束自动释放
    db: Session = Depends(get_db),
) -> EmployeeInfo:
    # 调用service层方法，传入db会话和员工id，查询数据库员工记录
    employee = get_employee_by_id(db, employee_id)

    # 判断：查询结果为空，说明没有该员工
    if employee is None:
        # 抛出404异常，前端收到404状态码 + 提示文本
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="员工不存在",
        )

    # 组装并返回Pydantic模型对象
    # employee是sqlalchemy ORM对象，从中取出字段映射到EmployeeInfo

    # return employee_to_info(employee)
    return EmployeeInfo(
        employee_id=employee.id,  # ORM员工主键id
        name=employee.name,  # 员工姓名
        email=employee.email,  # 员工邮箱
        department=employee.department.name,  # 关联部门表，取出部门名称（一对多关联）
        role=employee.role,  # 员工角色
    )


def employee_to_info(employee) -> EmployeeInfo:
    return EmployeeInfo(
        employee_id=employee.id,
        name=employee.name,
        email=employee.email,
        department=employee.department.name,
        role=employee.role,
    )


@router.get("", response_model=list[EmployeeInfo])
def list_employees_api(
    db: Session = Depends(get_db),
) -> list[EmployeeInfo]:
    employees = list_employees(db)
    return [employee_to_info(employee) for employee in employees]
