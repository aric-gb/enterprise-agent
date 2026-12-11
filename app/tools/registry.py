from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from sqlalchemy.orm import Session

from app.observability import agent_span, mark_span_status
from app.tools.execution import ToolTimeoutError, run_with_timeout
from app.tools.employee_tools import get_employee
from app.tools.ticket_tools import create_ticket, get_ticket

ToolHandler = Callable[..., dict[str, Any]]


class ToolExecutionError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ToolSpec:
    schema: dict[str, Any]
    handler: ToolHandler
    requires_actor: bool = False
    timeout_seconds: float | None = None


GET_EMPLOYEE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "get_employee",
        "description": "根据员工姓名查询员工编号、部门和角色。",
        "parameters": {
            "type": "object",
            "properties": {
                "employee_name": {
                    "type": "string",
                    "description": "要查询的员工姓名，例如张三",
                }
            },
            "required": ["employee_name"],
            "additionalProperties": False,
        },
    },
}


CREATE_TICKET_SCHEMA = {
    "type": "function",
    "function": {
        "name": "create_ticket",
        "description": (
            "为指定员工创建 IT 服务工单并写入 PostgreSQL。"
            "调用前应尽量确认员工真实存在。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "employee_name": {
                    "type": "string",
                    "description": "工单提交员工姓名",
                },
                "title": {
                    "type": "string",
                    "description": "简短的工单标题",
                },
                "description": {
                    "type": "string",
                    "description": "故障或需求的详细描述",
                },
                "priority": {
                    "type": "string",
                    "enum": [
                        "low",
                        "medium",
                        "high",
                        "critical",
                    ],
                    "description": "工单优先级",
                },
            },
            "required": [
                "employee_name",
                "title",
                "description",
                "priority",
            ],
            "additionalProperties": False,
        },
    },
}


GET_TICKET_SCHEMA = {
    "type": "function",
    "function": {
        "name": "get_ticket",
        "description": "根据工单编号查询工单、员工和部门信息。",
        "parameters": {
            "type": "object",
            "properties": {
                "ticket_no": {
                    "type": "string",
                    "description": "工单编号，例如 TKT-202611-001",
                }
            },
            "required": ["ticket_no"],
            "additionalProperties": False,
        },
    },
}

# 一个路由注册表：字符串工具名 → 对应的 schema + 处理函数 handler
TOOL_REGISTRY: dict[str, ToolSpec] = {
    "get_employee": ToolSpec(
        schema=GET_EMPLOYEE_SCHEMA,
        handler=get_employee,
    ),
    "create_ticket": ToolSpec(
        schema=CREATE_TICKET_SCHEMA,
        handler=create_ticket,
        requires_actor=True,
    ),
    "get_ticket": ToolSpec(
        schema=GET_TICKET_SCHEMA,
        handler=get_ticket,
    ),
}


TOOL_SCHEMAS = [spec.schema for spec in TOOL_REGISTRY.values()]


def _execute_tool_impl(
    db: Session,
    tool_name: str,
    raw_arguments: str | dict[str, Any],
    *,
    actor_employee_id: int | None = None,
) -> dict[str, Any]:
    spec = TOOL_REGISTRY.get(tool_name)

    if spec is None:
        raise ToolExecutionError(
            "unknown_tool",
            f"工具 {tool_name} 未注册，禁止执行",
        )

    try:
        if isinstance(raw_arguments, str):
            arguments = json.loads(raw_arguments)
        else:
            arguments = raw_arguments
    except json.JSONDecodeError as exc:
        raise ToolExecutionError(
            "invalid_tool_arguments",
            "工具参数不是合法 JSON",
        ) from exc

    if not isinstance(arguments, dict):
        raise ToolExecutionError(
            "invalid_tool_arguments",
            "工具参数必须是 JSON 对象",
        )

    def invoke() -> dict[str, Any]:
        if spec.requires_actor:
            return spec.handler(
                db=db,
                actor_employee_id=actor_employee_id,
                **arguments,
            )

        return spec.handler(db=db, **arguments)

    try:
        return run_with_timeout(
            invoke,
            timeout_seconds=spec.timeout_seconds,
            tool_name=tool_name,
        )
    except ToolTimeoutError as exc:
        raise ToolExecutionError(
            "tool_timeout",
            str(exc),
        ) from exc
    except TypeError as exc:
        raise ToolExecutionError(
            "invalid_tool_arguments",
            "工具参数缺失或包含未知字段",
        ) from exc
    except ToolExecutionError:
        raise
    except Exception as exc:
        raise ToolExecutionError(
            "tool_execution_failed",
            "工具执行失败",
        ) from exc


def execute_tool(
    db: Session,
    tool_name: str,
    raw_arguments: str | dict[str, Any],
    *,
    actor_employee_id: int | None = None,
) -> dict[str, Any]:
    with agent_span(
        f"tool.{tool_name or 'unknown'}",
        node_name="executor",
        tool_name=tool_name,
        input_data={
            "raw_arguments": raw_arguments,
            "actor_employee_id": actor_employee_id,
        },
        input_max_chars=16_000,
    ) as span:
        try:
            result = _execute_tool_impl(
                db,
                tool_name,
                raw_arguments,
                actor_employee_id=actor_employee_id,
            )
        except ToolExecutionError as exc:
            mark_span_status(
                span,
                success=False,
                error=str(exc),
                error_type=exc.code,
            )
            raise

        success = bool(result.get("success", True))
        mark_span_status(
            span,
            success=success,
            output=result,
            error=(
                None
                if success
                else str(result.get("message") or result.get("error") or "")
            ),
            error_type=(
                None
                if success
                else str(result.get("error") or "tool_failed")
            ),
        )
        return result
