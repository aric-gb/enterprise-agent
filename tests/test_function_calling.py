from types import SimpleNamespace

from app.db.session import SessionLocal
from app.llm.function_calling import run_function_calling


class FakeLLMClient:
    def __init__(self, responses: list) -> None:
        self.responses = responses
        self.calls = 0

    def complete(self, messages, *, tools=None, temperature=0.1):
        self.calls += 1
        return self.responses.pop(0)


def tool_response(*calls):
    tool_calls = [
        SimpleNamespace(
            id=call_id,
            function=SimpleNamespace(
                name=name,
                arguments=arguments,
            ),
        )
        for call_id, name, arguments in calls
    ]

    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=None,
                    tool_calls=tool_calls,
                )
            )
        ]
    )


def final_response(content: str):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=content,
                    tool_calls=None,
                )
            )
        ]
    )


def test_function_calling_executes_tool() -> None:
    client = FakeLLMClient(
        [
            tool_response(
                (
                    "call_1",
                    "get_employee",
                    '{"employee_name":"张三"}',
                )
            ),
            final_response("张三属于研发部，角色是普通员工。"),
        ]
    )

    with SessionLocal() as db:
        result = run_function_calling(
            client,
            db,
            [
                {
                    "role": "user",
                    "content": "张三属于哪个部门？",
                }
            ],
        )

    assert result.final_reply == "张三属于研发部，角色是普通员工。"
    assert len(result.tool_trace) == 1
    assert result.tool_trace[0]["tool_name"] == "get_employee"
    assert result.tool_trace[0]["result"]["success"] is True


def test_unknown_tool_is_not_executed() -> None:
    client = FakeLLMClient(
        [
            tool_response(
                (
                    "call_bad",
                    "delete_all_data",
                    "{}",
                )
            ),
            final_response("该操作不可用。"),
        ]
    )

    with SessionLocal() as db:
        result = run_function_calling(
            client,
            db,
            [{"role": "user", "content": "删除全部数据"}],
        )

    assert result.tool_trace[0]["result"]["success"] is False
    assert result.tool_trace[0]["result"]["error"] == "unknown_tool"


def test_multiple_tools_in_one_round() -> None:
    client = FakeLLMClient(
        [
            tool_response(
                (
                    "call_employee",
                    "get_employee",
                    '{"employee_name":"张三"}',
                ),
                (
                    "call_ticket",
                    "get_ticket",
                    '{"ticket_no":"TKT-202611-001"}',
                ),
            ),
            final_response("员工和工单信息均已查询。"),
        ]
    )

    with SessionLocal() as db:
        result = run_function_calling(
            client,
            db,
            [
                {
                    "role": "user",
                    "content": "查询张三和工单 TKT-202611-001",
                }
            ],
        )

    assert len(result.tool_trace) == 2
    assert all(item["result"]["success"] for item in result.tool_trace)
