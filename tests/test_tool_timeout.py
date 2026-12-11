from __future__ import annotations

import time
from dataclasses import replace

import pytest

from app.db.session import SessionLocal
from app.tools.execution import ToolTimeoutError, run_with_timeout
from app.tools.registry import (
    TOOL_REGISTRY,
    ToolExecutionError,
    execute_tool,
)


def test_timeout_runner_stops_waiting_for_slow_operation() -> None:
    with pytest.raises(ToolTimeoutError):
        run_with_timeout(
            lambda: time.sleep(0.2),
            timeout_seconds=0.02,
            tool_name="slow_test",
        )


def test_tool_timeout_returns_controlled_error(monkeypatch) -> None:
    original = TOOL_REGISTRY["get_employee"]

    def slow_employee(**kwargs):
        time.sleep(0.2)
        return {"success": True}

    monkeypatch.setitem(
        TOOL_REGISTRY,
        "get_employee",
        replace(
            original,
            handler=slow_employee,
            timeout_seconds=0.02,
        ),
    )

    with SessionLocal() as db:
        with pytest.raises(ToolExecutionError) as exc_info:
            execute_tool(
                db,
                "get_employee",
                {"employee_name": "张三"},
            )

    assert exc_info.value.code == "tool_timeout"
