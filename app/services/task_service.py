from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.db.models import AgentTask, AgentTaskStep, Employee
from app.agent.task_schemas import TaskPlan, TaskStatus, TaskStepStatus


class TaskNotFoundError(LookupError):
    pass


class TaskPermissionError(PermissionError):
    pass


def create_task(
    db: Session,
    *,
    objective: str,
    actor_employee_id: int,
    session_id: UUID | None,
) -> AgentTask:
    actor = db.get(Employee, actor_employee_id)

    if actor is None:
        raise TaskPermissionError("当前登录员工不存在")

    task = AgentTask(
        task_id=uuid4(),
        session_id=session_id,
        actor_employee_id=actor_employee_id,
        objective=objective,
        status=TaskStatus.PENDING.value,
    )
    db.add(task)
    db.commit()
    db.refresh(task)
    return task


def save_plan(db: Session, task_id: UUID, plan: TaskPlan) -> None:
    task = db.get(AgentTask, task_id)

    if task is None:
        raise TaskNotFoundError("任务不存在")

    task.plan = plan.model_dump(mode="json")
    task.status = TaskStatus.RUNNING.value
    task.started_at = datetime.now(timezone.utc)

    for order, step in enumerate(plan.steps, start=1):
        db.add(
            AgentTaskStep(
                task_id=task.task_id,
                step_id=step.step_id,
                step_order=order,
                description=step.description,
                tool_name=step.tool_name,
                status=TaskStepStatus.PENDING.value,
            )
        )

    db.commit()


def replace_remaining_steps(
    db: Session,
    *,
    task_id: UUID,
    plan: TaskPlan,
    completed_step_ids: list[str],
) -> None:
    task = db.get(AgentTask, task_id)

    if task is None:
        raise TaskNotFoundError("任务不存在")

    completed = set(completed_step_ids)
    for step in list(task.steps):
        if step.step_id not in completed:
            db.delete(step)
    db.flush()

    existing_ids = {
        step.step_id
        for step in db.scalars(
            select(AgentTaskStep).where(
                AgentTaskStep.task_id == task_id
            )
        ).all()
    }

    for order, step in enumerate(plan.steps, start=1):
        if step.step_id in existing_ids:
            continue

        db.add(
            AgentTaskStep(
                task_id=task.task_id,
                step_id=step.step_id,
                step_order=order,
                description=step.description,
                tool_name=step.tool_name,
                status=TaskStepStatus.PENDING.value,
            )
        )

    task.plan = plan.model_dump(mode="json")
    task.status = TaskStatus.RUNNING.value
    db.commit()


def mark_step_running(
    db: Session,
    *,
    task_id: UUID,
    step_id: str,
) -> AgentTaskStep:
    step = db.scalar(
        select(AgentTaskStep).where(
            AgentTaskStep.task_id == task_id,
            AgentTaskStep.step_id == step_id,
        )
    )

    if step is None:
        raise TaskNotFoundError(f"任务步骤不存在：{step_id}")

    step.status = TaskStepStatus.RUNNING.value
    step.started_at = datetime.now(timezone.utc)

    task = db.get(AgentTask, task_id)
    if task is not None:
        task.status = TaskStatus.RUNNING.value

    db.commit()
    return step


def mark_step_retrying(
    db: Session,
    *,
    task_id: UUID,
    step_id: str,
    retry_count: int,
) -> None:
    step = db.scalar(
        select(AgentTaskStep).where(
            AgentTaskStep.task_id == task_id,
            AgentTaskStep.step_id == step_id,
        )
    )

    if step is None:
        raise TaskNotFoundError(f"任务步骤不存在：{step_id}")

    step.status = TaskStepStatus.RETRYING.value
    step.retry_count = retry_count
    db.commit()


def save_step_result(
    db: Session,
    *,
    task_id: UUID,
    step_id: str,
    success: bool,
    output: dict[str, Any] | None,
    error: str | None,
    retry_count: int,
) -> None:
    step = db.scalar(
        select(AgentTaskStep).where(
            AgentTaskStep.task_id == task_id,
            AgentTaskStep.step_id == step_id,
        )
    )

    if step is None:
        raise TaskNotFoundError(f"任务步骤不存在：{step_id}")

    step.status = (
        TaskStepStatus.SUCCEEDED.value
        if success
        else TaskStepStatus.FAILED.value
    )
    step.output_json = output
    step.error = error
    step.retry_count = retry_count
    step.finished_at = datetime.now(timezone.utc)
    db.commit()


def finalize_task(
    db: Session,
    *,
    task_id: UUID,
    status: TaskStatus,
    verification: dict[str, Any],
    report_markdown: str | None,
    termination_reason: str | None,
) -> None:
    task = db.get(AgentTask, task_id)

    if task is None:
        raise TaskNotFoundError("任务不存在")

    task.status = status.value
    task.verification = verification
    task.report_markdown = report_markdown
    task.termination_reason = termination_reason
    task.completed_at = datetime.now(timezone.utc)
    db.commit()


def get_task_for_actor(
    db: Session,
    *,
    task_id: UUID,
    actor_employee_id: int,
) -> AgentTask:
    task = db.scalar(
        select(AgentTask)
        .options(selectinload(AgentTask.steps))
        .where(AgentTask.task_id == task_id)
    )

    if task is None:
        raise TaskNotFoundError("任务不存在")

    if task.actor_employee_id != actor_employee_id:
        raise TaskPermissionError("无权访问其他员工的任务")

    return task

