from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class TaskStatus(StrEnum):
    PENDING = "pending"
    PLANNING = "planning"
    RUNNING = "running"
    COMPLETED = "completed"
    PARTIAL = "partial"
    WAITING_HUMAN = "waiting_human"
    FAILED = "failed"


class TaskStepStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    RETRYING = "retrying"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    BLOCKED = "blocked"


class PlanStep(BaseModel):
    step_id: str = Field(pattern=r"^S\d+$")
    description: str = Field(min_length=2)
    tool_name: str = Field(min_length=2)
    arguments: dict[str, Any] = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list)
    acceptance_criteria: list[str] = Field(default_factory=list)
    retryable: bool = True
    max_retries: int = Field(default=1, ge=0, le=2)


class TaskPlan(BaseModel):
    objective: str = Field(min_length=2)
    analysis_days: int = Field(default=3, ge=1, le=90)
    acceptance_criteria: list[str] = Field(min_length=1)
    steps: list[PlanStep] = Field(min_length=1, max_length=8)
    deadline_seconds: int = Field(default=60, ge=10, le=300)

    @model_validator(mode="after")
    def validate_dependencies(self) -> TaskPlan:
        step_ids = [step.step_id for step in self.steps]

        if len(step_ids) != len(set(step_ids)):
            raise ValueError("step_id 不能重复")

        known_ids = set(step_ids)

        for step in self.steps:
            unknown = set(step.depends_on) - known_ids
            if unknown:
                raise ValueError(
                    f"{step.step_id} 依赖不存在的步骤：{sorted(unknown)}"
                )

        visiting: set[str] = set()
        visited: set[str] = set()
        dependencies = {
            step.step_id: set(step.depends_on)
            for step in self.steps
        }

        def visit(step_id: str) -> None:
            if step_id in visiting:
                raise ValueError("任务计划存在循环依赖")

            if step_id in visited:
                return

            visiting.add(step_id)
            for dependency in dependencies[step_id]:
                visit(dependency)
            visiting.remove(step_id)
            visited.add(step_id)

        for step_id in step_ids:
            visit(step_id)

        return self


class StepVerification(BaseModel):
    passed: bool
    issues: list[str] = Field(default_factory=list)


class FinalVerification(BaseModel):
    passed: bool
    issues: list[str] = Field(default_factory=list)
    status: TaskStatus


class ReplanResult(BaseModel):
    reason: str = Field(min_length=2)
    steps: list[PlanStep] = Field(min_length=1, max_length=8)

