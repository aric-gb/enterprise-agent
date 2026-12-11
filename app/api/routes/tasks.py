from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.agent.generic_task_graph import run_complex_task
from app.api.dependencies import (
    KnowledgeSearch,
    get_chat_llm_client,
    get_knowledge_search,
)
from app.db.models import AgentTask
from app.db.session import get_db
from app.llm.client import LLMClient
from app.schemas.task import (
    TaskCreateRequest,
    TaskInfo,
    TaskReportResponse,
    TaskStepInfo,
)
from app.security import (
    Principal,
    enforce_task_rate_limit,
    get_current_principal,
    resolve_actor_employee_id,
)
from app.services.task_service import (
    TaskNotFoundError,
    TaskPermissionError,
    get_task_for_actor,
)

router = APIRouter(
    prefix="/api/tasks",
    tags=["tasks"],
)


def task_to_info(
    task: AgentTask,
    *,
    trace_id: str = "",
) -> TaskInfo:
    return TaskInfo(
        task_id=task.task_id,
        trace_id=trace_id,
        session_id=task.session_id,
        actor_employee_id=task.actor_employee_id,
        objective=task.objective,
        status=task.status,
        plan=task.plan,
        verification=task.verification,
        report_markdown=task.report_markdown,
        termination_reason=task.termination_reason,
        created_at=task.created_at,
        started_at=task.started_at,
        completed_at=task.completed_at,
        steps=[
            TaskStepInfo(
                step_id=step.step_id,
                step_order=step.step_order,
                description=step.description,
                tool_name=step.tool_name,
                status=step.status,
                retry_count=step.retry_count,
                error=step.error,
            )
            for step in task.steps
        ],
    )


@router.post(
    "",
    response_model=TaskInfo,
    status_code=status.HTTP_201_CREATED,
)
def create_task_api(
    payload: TaskCreateRequest,
    db: Session = Depends(get_db),
    planner_client: LLMClient = Depends(get_chat_llm_client),
    knowledge_search: KnowledgeSearch = Depends(get_knowledge_search),
    principal: Principal | None = Depends(get_current_principal),
    _: None = Depends(enforce_task_rate_limit),
) -> TaskInfo:
    actor_employee_id = resolve_actor_employee_id(
        payload.actor_employee_id,
        principal,
    )
    if actor_employee_id is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="缺少当前员工身份",
        )
    try:
        result = run_complex_task(
            db,
            objective=payload.objective,
            actor_employee_id=actor_employee_id,
            session_id=payload.session_id,
            planner_client=planner_client,
            knowledge_retriever=knowledge_search,
        )
        task = get_task_for_actor(
            db,
            task_id=result.task_id,
            actor_employee_id=actor_employee_id,
        )
    except TaskPermissionError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="复杂任务执行失败",
        ) from exc

    return task_to_info(
        task,
        trace_id=result.trace_id,
    )


@router.get("/{task_id}", response_model=TaskInfo)
def get_task_api(
    task_id: UUID,
    actor_employee_id: int | None = Query(default=None, ge=1),
    db: Session = Depends(get_db),
    principal: Principal | None = Depends(get_current_principal),
) -> TaskInfo:
    actor_employee_id = resolve_actor_employee_id(
        actor_employee_id,
        principal,
    )
    if actor_employee_id is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="缺少当前员工身份",
        )
    try:
        task = get_task_for_actor(
            db,
            task_id=task_id,
            actor_employee_id=actor_employee_id,
        )
    except TaskNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except TaskPermissionError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc

    return task_to_info(task)


@router.get("/{task_id}/report", response_model=TaskReportResponse)
def get_task_report_api(
    task_id: UUID,
    actor_employee_id: int | None = Query(default=None, ge=1),
    db: Session = Depends(get_db),
    principal: Principal | None = Depends(get_current_principal),
) -> TaskReportResponse:
    actor_employee_id = resolve_actor_employee_id(
        actor_employee_id,
        principal,
    )
    if actor_employee_id is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="缺少当前员工身份",
        )
    try:
        task = get_task_for_actor(
            db,
            task_id=task_id,
            actor_employee_id=actor_employee_id,
        )
    except TaskNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except TaskPermissionError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc

    if not task.report_markdown:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="任务尚未生成报告",
        )

    return TaskReportResponse(
        task_id=task.task_id,
        status=task.status,
        report_markdown=task.report_markdown,
    )
