from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field


class TaskCreateRequest(BaseModel):
    objective: str = Field(min_length=5, max_length=2000)
    actor_employee_id: int | None = Field(default=None, ge=1)
    session_id: UUID | None = None


class TaskStepInfo(BaseModel):
    step_id: str
    step_order: int
    description: str
    tool_name: str | None
    status: str
    retry_count: int
    error: str | None = None
    output: dict[str, Any] | None = None


class TaskInfo(BaseModel):
    task_id: UUID
    trace_id: str = ""
    session_id: UUID | None
    actor_employee_id: int
    objective: str
    status: str
    plan: dict[str, Any] | None
    verification: dict[str, Any] | None
    report_markdown: str | None
    termination_reason: str | None
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
    steps: list[TaskStepInfo]


class TaskReportResponse(BaseModel):
    task_id: UUID
    status: str
    report_markdown: str
