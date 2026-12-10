from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, Literal, TypedDict
from uuid import UUID

from langgraph.graph import END, StateGraph
from sqlalchemy.orm import Session

from app.agent.task_planner import (
    build_default_task_plan,
    generate_plan,
    generate_replan,
    validate_plan_for_registry,
)
from app.agent.profiles import AgentProfile, V3_PROFILE
from app.agent.task_schemas import (
    FinalVerification,
    PlanStep,
    TaskPlan,
    TaskStatus,
)
from app.db.models import AgentTask
from app.llm.client import LLMClient
from app.observability import (
    agent_span,
    get_current_trace_id,
    mark_span_status,
    observe_node,
    trace_request_context,
)
from app.services.knowledge_service import KnowledgeHit, search_knowledge
from app.services.task_service import (
    create_task,
    finalize_task,
    get_task_for_actor,
    mark_step_retrying,
    mark_step_running,
    replace_remaining_steps,
    save_plan,
    save_step_result,
)
from app.services.ticket_analysis_service import TicketAnalysisPermissionError
from app.tools.capability_registry import (
    CAPABILITY_REGISTRY,
    CapabilityContext,
    execute_capability,
)

KnowledgeRetriever = Callable[..., list[KnowledgeHit]]
DEFAULT_DEADLINE_SECONDS = 60
MAX_TASK_STEPS = 8
MAX_REPLANS = 1


class TaskState(TypedDict, total=False):
    task_id: str
    session_id: str | None
    actor_employee_id: int
    objective: str
    analysis_days: int
    plan: dict[str, Any]
    status: str
    step_results: dict[str, dict[str, Any]]
    completed_step_ids: list[str]
    current_step_id: str
    retry_counts: dict[str, int]
    step_count: int
    max_steps: int
    replan_count: int
    started_at: float
    deadline_seconds: int
    tool_trace: list[dict[str, Any]]
    sources: list[dict[str, Any]]
    report_markdown: str
    verification: dict[str, Any]
    termination_reason: str
    replan_reason: str


@dataclass(frozen=True)
class ComplexTaskResult:
    task_id: UUID
    status: str
    objective: str
    plan: dict[str, Any] | None
    report_markdown: str | None
    verification: dict[str, Any] | None
    termination_reason: str | None
    replan_count: int = 0
    tool_trace: list[dict[str, Any]] = field(default_factory=list)
    sources: list[dict[str, Any]] = field(default_factory=list)
    trace_id: str = ""


def _plan_from_state(state: TaskState) -> TaskPlan:
    return TaskPlan.model_validate(state["plan"])


def _step_by_id(plan: TaskPlan, step_id: str) -> PlanStep:
    for step in plan.steps:
        if step.step_id == step_id:
            return step
    raise ValueError(f"未知步骤：{step_id}")


def _next_step(
    plan: TaskPlan,
    completed_step_ids: list[str],
) -> PlanStep | None:
    completed = set(completed_step_ids)

    for step in plan.steps:
        if step.step_id in completed:
            continue
        if set(step.depends_on).issubset(completed):
            return step

    return None


def _resolve_reference(reference: str, state: TaskState) -> Any:
    if reference == "objective":
        return state["objective"]

    prefix = "steps."
    if not reference.startswith(prefix):
        raise ValueError(f"非法引用：{reference}")

    parts = reference.split(".")
    if len(parts) < 3 or parts[2] != "output":
        raise ValueError(f"非法引用：{reference}")

    step_id = parts[1]
    result = state.get("step_results", {}).get(step_id)

    if result is None or result.get("status") != "succeeded":
        raise ValueError(f"引用步骤尚未成功：{step_id}")

    value: Any = result["output"]
    for key in parts[3:]:
        if not isinstance(value, dict) or key not in value:
            raise ValueError(f"引用路径不存在：{reference}")
        value = value[key]

    return value


def _resolve_value(value: Any, state: TaskState) -> Any:
    if isinstance(value, dict):
        if set(value) == {"ref"}:
            return _resolve_reference(str(value["ref"]), state)
        return {
            key: _resolve_value(child, state)
            for key, child in value.items()
        }

    if isinstance(value, list):
        return [_resolve_value(child, state) for child in value]

    return value


def _validate_output(step: PlanStep, output: dict[str, Any]) -> list[str]:
    capability = CAPABILITY_REGISTRY[step.tool_name]
    missing = set(capability.output_required_keys) - set(output)
    issues = [f"缺少字段：{name}" for name in sorted(missing)]

    if step.tool_name == "list_tickets":
        if output.get("ticket_count") != len(output.get("tickets", [])):
            issues.append("ticket_count 与 tickets 数量不一致")

    if step.tool_name == "generate_report":
        if not str(output.get("report_markdown", "")).strip():
            issues.append("报告正文为空")

    return issues


def _compose_result_markdown(
    plan: TaskPlan,
    state: TaskState,
) -> str:
    lines = ["# 复杂任务执行结果", ""]

    for step in plan.steps:
        result = state.get("step_results", {}).get(step.step_id, {})
        if result.get("status") != "succeeded":
            continue

        output = result.get("output") or {}
        lines.extend(
            [
                f"## {step.step_id}. {step.description}",
                "",
            ]
        )

        if step.tool_name == "list_department_employees":
            for employee in output.get("employees", []):
                lines.append(
                    f"- {employee['name']}（"
                    f"{employee['department']}，{employee['role']}）"
                )
        elif step.tool_name == "list_tickets":
            lines.extend(
                [
                    "| 工单编号 | 员工 | 类型 | 优先级 | 状态 | 创建时间 |",
                    "|---|---|---|---|---|---|",
                ]
            )
            for ticket in output.get("tickets", []):
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            str(ticket["ticket_no"]),
                            str(ticket["employee_name"]),
                            str(ticket["category"]),
                            str(ticket["priority"]),
                            str(ticket["status"]),
                            str(ticket["created_at"]),
                        ]
                    )
                    + " |"
                )
        elif step.tool_name == "aggregate_tickets":
            group_fields = output.get("group_by", ["category"])
            header = " | ".join(group_fields) + " | 工单数"
            separator = " | ".join("---" for _ in group_fields) + " | ---"
            lines.extend([f"| {header} |", f"| {separator} |"])
            for group in output.get("groups", []):
                values = [
                    str(group.get("group_values", {}).get(field, ""))
                    or "未分配"
                    for field in group_fields
                ]
                lines.append(
                    "| "
                    + " | ".join([*values, str(group["count"])])
                    + " |"
                )
        elif step.tool_name == "detect_recurring_issues":
            for issue in output.get("recurring_issues", []):
                lines.append(
                    f"- {issue['category']}：{issue['count']} 次"
                )
        elif step.tool_name == "search_knowledge":
            for source in output.get("sources", []):
                lines.append(
                    f"- 《{source['title']}》{source['section_path']}"
                )
        else:
            lines.append(
                "```json\n"
                + json.dumps(
                    output,
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n```"
            )

        lines.append("")

    return "\n".join(lines).strip() + "\n"


def create_task_graph(
    db: Session,
    *,
    planner_client: LLMClient | None = None,
    knowledge_retriever: KnowledgeRetriever = search_knowledge,
    profile: AgentProfile = V3_PROFILE,
):
    workflow = StateGraph(TaskState)

    def planner_node(state: TaskState) -> dict[str, Any]:
        plan = generate_plan(
            planner_client,
            state["objective"],
            max_attempts=2 if profile.recovery_enabled else 1,
        )
        validate_plan_for_registry(plan)
        save_plan(db, UUID(state["task_id"]), plan)

        return {
            "analysis_days": plan.analysis_days,
            "plan": plan.model_dump(mode="json"),
            "status": TaskStatus.RUNNING.value,
            "step_results": {},
            "completed_step_ids": [],
            "current_step_id": "",
            "retry_counts": {},
            "step_count": 0,
            "max_steps": MAX_TASK_STEPS,
            "replan_count": 0,
            "started_at": time.monotonic(),
            "deadline_seconds": plan.deadline_seconds,
            "tool_trace": [],
            "sources": [],
            "report_markdown": "",
            "verification": {},
            "termination_reason": "",
            "replan_reason": "",
        }

    def executor_node(state: TaskState) -> dict[str, Any]:
        if time.monotonic() - state["started_at"] > state["deadline_seconds"]:
            return {
                "status": TaskStatus.FAILED.value,
                "termination_reason": "task_timeout",
            }

        if state["step_count"] >= state["max_steps"]:
            return {
                "status": TaskStatus.FAILED.value,
                "termination_reason": "task_step_limit",
            }

        plan = _plan_from_state(state)
        current_step_id = state.get("current_step_id", "")
        step = (
            _step_by_id(plan, current_step_id)
            if current_step_id
            else _next_step(plan, state.get("completed_step_ids", []))
        )

        if step is None:
            return {
                "status": TaskStatus.RUNNING.value,
                "current_step_id": "",
            }

        task_id = UUID(state["task_id"])
        retry_count = state.get("retry_counts", {}).get(step.step_id, 0)
        mark_step_running(db, task_id=task_id, step_id=step.step_id)

        try:
            arguments = _resolve_value(step.arguments, state)
            result = execute_capability(
                CapabilityContext(
                    db=db,
                    actor_employee_id=state["actor_employee_id"],
                    knowledge_retriever=knowledge_retriever,
                ),
                tool_name=step.tool_name,
                arguments=arguments,
            )
            output = result.output
            step_sources = result.sources
            error = None
            success = True
        except TicketAnalysisPermissionError as exc:
            output = None
            step_sources = []
            error = f"permission_denied: {exc}"
            success = False
        except Exception as exc:
            output = None
            step_sources = []
            error = f"step_execution_failed: {exc}"
            success = False

        save_step_result(
            db,
            task_id=task_id,
            step_id=step.step_id,
            success=success,
            output=output,
            error=error,
            retry_count=retry_count,
        )

        new_results = dict(state.get("step_results", {}))
        new_results[step.step_id] = {
            "status": "succeeded" if success else "failed",
            "output": output,
            "error": error,
        }
        new_sources = list(state.get("sources", []))
        for source in step_sources:
            if source not in new_sources:
                new_sources.append(source)

        trace = {
            "tool_name": step.tool_name,
            "arguments": arguments if success else {
                "step_id": step.step_id,
            },
            "result": {"success": True, **(output or {})}
            if success
            else {
                "success": False,
                "error": error,
            },
        }

        return {
            "step_results": new_results,
            "current_step_id": step.step_id,
            "step_count": state["step_count"] + 1,
            "tool_trace": [*state.get("tool_trace", []), trace],
            "sources": new_sources,
        }

    def step_verifier_node(state: TaskState) -> dict[str, Any]:
        step_id = state.get("current_step_id", "")
        result = state.get("step_results", {}).get(step_id)
        plan = _plan_from_state(state)

        if result is None:
            return {
                "status": TaskStatus.FAILED.value,
                "termination_reason": "step_result_missing",
            }

        output_issues = (
            _validate_output(
                _step_by_id(plan, step_id),
                result.get("output") or {},
            )
            if (
                profile.verifier_enabled
                and result["status"] == "succeeded"
            )
            else []
        )

        if result["status"] == "succeeded" and not output_issues:
            completed = list(
                dict.fromkeys(
                    [
                        *state.get("completed_step_ids", []),
                        step_id,
                    ]
                )
            )
            return {
                "completed_step_ids": completed,
                "current_step_id": "",
                "status": TaskStatus.RUNNING.value,
            }

        plan_step = _step_by_id(plan, step_id)
        retry_count = state.get("retry_counts", {}).get(step_id, 0)
        error = result.get("error") or "; ".join(output_issues)

        if error.startswith("permission_denied:"):
            return {
                "status": TaskStatus.WAITING_HUMAN.value,
                "termination_reason": "permission_denied",
            }

        if (
            profile.recovery_enabled
            and plan_step.retryable
            and retry_count < plan_step.max_retries
        ):
            next_retry_count = retry_count + 1
            retry_counts = dict(state.get("retry_counts", {}))
            retry_counts[step_id] = next_retry_count
            mark_step_retrying(
                db,
                task_id=UUID(state["task_id"]),
                step_id=step_id,
                retry_count=next_retry_count,
            )
            return {
                "retry_counts": retry_counts,
                "status": TaskStatus.RUNNING.value,
                "termination_reason": "",
            }

        if (
            profile.recovery_enabled
            and
            planner_client is not None
            and state.get("replan_count", 0) < MAX_REPLANS
        ):
            return {
                "status": "replanning",
                "termination_reason": "step_retry_exhausted",
            }

        return {
            "status": TaskStatus.FAILED.value,
            "termination_reason": "step_retry_exhausted",
        }

    def route_after_step(
        state: TaskState,
    ) -> Literal["executor", "replanner", "final_verifier", "fallback"]:
        if state["status"] == "replanning":
            return "replanner"

        if state["status"] in {
            TaskStatus.FAILED.value,
            TaskStatus.WAITING_HUMAN.value,
        }:
            return "fallback"

        plan = _plan_from_state(state)
        if set(state.get("completed_step_ids", [])) == {
            step.step_id for step in plan.steps
        }:
            return "final_verifier"

        return "executor"

    def replanner_node(state: TaskState) -> dict[str, Any]:
        plan = _plan_from_state(state)
        failed_id = state.get("current_step_id", "")
        failed_step = _step_by_id(plan, failed_id)
        failed_result = state.get("step_results", {}).get(failed_id, {})
        completed = set(state.get("completed_step_ids", []))
        completed_steps = [
            {
                "step_id": step.step_id,
                "description": step.description,
                "tool_name": step.tool_name,
            }
            for step in plan.steps
            if step.step_id in completed
        ]
        replan = generate_replan(
            planner_client,
            objective=state["objective"],
            completed_steps=completed_steps,
            failed_step=failed_step.model_dump(mode="json"),
            error=str(failed_result.get("error", "unknown error")),
        )

        if replan is None:
            return {
                "status": TaskStatus.FAILED.value,
                "termination_reason": "replanning_failed",
            }

        completed_plan_steps = [
            step for step in plan.steps if step.step_id in completed
        ]
        new_plan = TaskPlan(
            objective=plan.objective,
            analysis_days=plan.analysis_days,
            acceptance_criteria=plan.acceptance_criteria,
            steps=[*completed_plan_steps, *replan.steps],
            deadline_seconds=plan.deadline_seconds,
        )

        try:
            validate_plan_for_registry(new_plan)
        except ValueError:
            return {
                "status": TaskStatus.FAILED.value,
                "termination_reason": "replanning_invalid",
            }

        replace_remaining_steps(
            db,
            task_id=UUID(state["task_id"]),
            plan=new_plan,
            completed_step_ids=list(completed),
        )
        retained_results = {
            step_id: value
            for step_id, value in state.get("step_results", {}).items()
            if step_id in completed
        }
        retained_retries = {
            step_id: value
            for step_id, value in state.get("retry_counts", {}).items()
            if step_id in completed
        }

        return {
            "plan": new_plan.model_dump(mode="json"),
            "step_results": retained_results,
            "retry_counts": retained_retries,
            "current_step_id": "",
            "replan_count": state.get("replan_count", 0) + 1,
            "replan_reason": replan.reason,
            "status": TaskStatus.RUNNING.value,
            "termination_reason": "",
        }

    def route_after_replan(
        state: TaskState,
    ) -> Literal["executor", "fallback"]:
        if state["status"] in {
            TaskStatus.FAILED.value,
            TaskStatus.WAITING_HUMAN.value,
        }:
            return "fallback"
        return "executor"

    def final_verifier_node(state: TaskState) -> dict[str, Any]:
        plan = _plan_from_state(state)
        completed = set(state.get("completed_step_ids", []))
        expected = {step.step_id for step in plan.steps}
        issues: list[str] = []

        if completed != expected:
            issues.append(f"未完成步骤：{sorted(expected - completed)}")

        report_step = next(
            (
                step
                for step in plan.steps
                if step.tool_name == "generate_report"
            ),
            None,
        )
        report = state.get("report_markdown", "")

        if report_step is not None:
            if not report:
                report = (
                    state.get("step_results", {})
                    .get(report_step.step_id, {})
                    .get("output", {})
                    .get("report_markdown", "")
                )
            if (
                profile.verifier_enabled
                and "# IT 故障分析报告" not in report
            ):
                issues.append("报告缺少标准标题")
        else:
            report = _compose_result_markdown(plan, state)

        status = (
            TaskStatus.COMPLETED
            if not issues
            else TaskStatus.PARTIAL
        )
        verification = FinalVerification(
            passed=not issues,
            issues=issues,
            status=status,
        ).model_dump(mode="json")

        finalize_task(
            db,
            task_id=UUID(state["task_id"]),
            status=status,
            verification=verification,
            report_markdown=report or None,
            termination_reason=None if not issues else "verification_partial",
        )

        return {
            "status": status.value,
            "verification": verification,
            "report_markdown": report,
            "termination_reason": "" if not issues else "verification_partial",
        }

    def fallback_node(state: TaskState) -> dict[str, Any]:
        status = TaskStatus(state.get("status", TaskStatus.FAILED.value))
        if status not in {
            TaskStatus.WAITING_HUMAN,
            TaskStatus.FAILED,
        }:
            status = TaskStatus.FAILED

        termination_reason = state.get("termination_reason") or "task_failed"
        verification = {
            "passed": False,
            "issues": [termination_reason],
            "status": status.value,
            "replan_count": state.get("replan_count", 0),
        }
        finalize_task(
            db,
            task_id=UUID(state["task_id"]),
            status=status,
            verification=verification,
            report_markdown=state.get("report_markdown") or None,
            termination_reason=termination_reason,
        )
        return {
            "status": status.value,
            "verification": verification,
            "termination_reason": termination_reason,
        }

    workflow.add_node(
        "planner",
        observe_node("planner", planner_node),
    )
    workflow.add_node(
        "executor",
        observe_node("executor", executor_node),
    )
    workflow.add_node(
        "step_verifier",
        observe_node("step_verifier", step_verifier_node),
    )
    workflow.add_node(
        "replanner",
        observe_node("replanner", replanner_node),
    )
    workflow.add_node(
        "final_verifier",
        observe_node("final_verifier", final_verifier_node),
    )
    workflow.add_node(
        "fallback",
        observe_node("fallback", fallback_node),
    )

    workflow.set_entry_point("planner")
    workflow.add_edge("planner", "executor")
    workflow.add_edge("executor", "step_verifier")
    workflow.add_conditional_edges(
        "step_verifier",
        route_after_step,
        {
            "executor": "executor",
            "replanner": "replanner",
            "final_verifier": "final_verifier",
            "fallback": "fallback",
        },
    )
    workflow.add_conditional_edges(
        "replanner",
        route_after_replan,
        {
            "executor": "executor",
            "fallback": "fallback",
        },
    )
    workflow.add_edge("final_verifier", END)
    workflow.add_edge("fallback", END)

    return workflow.compile()


def _run_complex_task_impl(
    db: Session,
    *,
    objective: str,
    actor_employee_id: int,
    session_id: UUID | None = None,
    planner_client: LLMClient | None = None,
    knowledge_retriever: KnowledgeRetriever = search_knowledge,
    profile: AgentProfile = V3_PROFILE,
) -> ComplexTaskResult:
    task = create_task(
        db,
        objective=objective,
        actor_employee_id=actor_employee_id,
        session_id=session_id,
    )
    graph = create_task_graph(
        db,
        planner_client=planner_client,
        knowledge_retriever=knowledge_retriever,
        profile=profile,
    )
    state: TaskState = {
        "task_id": str(task.task_id),
        "session_id": str(session_id) if session_id else None,
        "actor_employee_id": actor_employee_id,
        "objective": objective,
        "status": TaskStatus.PENDING.value,
        "step_results": {},
        "completed_step_ids": [],
        "current_step_id": "",
        "retry_counts": {},
        "step_count": 0,
        "max_steps": MAX_TASK_STEPS,
        "replan_count": 0,
        "tool_trace": [],
        "sources": [],
        "report_markdown": "",
        "verification": {},
        "termination_reason": "",
        "replan_reason": "",
    }
    result = graph.invoke(
        state,
        config={"recursion_limit": 30},
    )
    task = get_task_for_actor(
        db,
        task_id=task.task_id,
        actor_employee_id=actor_employee_id,
    )

    return ComplexTaskResult(
        task_id=task.task_id,
        status=str(result.get("status", task.status)),
        objective=objective,
        plan=result.get("plan"),
        report_markdown=result.get("report_markdown") or task.report_markdown,
        verification=result.get("verification"),
        termination_reason=result.get("termination_reason") or None,
        replan_count=int(result.get("replan_count", 0)),
        tool_trace=list(result.get("tool_trace", [])),
        sources=list(result.get("sources", [])),
    )


def run_complex_task(
    db: Session,
    *,
    objective: str,
    actor_employee_id: int,
    session_id: UUID | None = None,
    planner_client: LLMClient | None = None,
    knowledge_retriever: KnowledgeRetriever = search_knowledge,
    profile: AgentProfile = V3_PROFILE,
) -> ComplexTaskResult:
    with trace_request_context(
        session_id=session_id,
        request_kind="complex_task",
    ):
        with agent_span(
            "agent.complex_task",
            node_name="complex_task",
            input_data={
                "objective": objective,
                "actor_employee_id": actor_employee_id,
            },
        ) as span:
            result = _run_complex_task_impl(
                db,
                objective=objective,
                actor_employee_id=actor_employee_id,
                session_id=session_id,
                planner_client=planner_client,
                knowledge_retriever=knowledge_retriever,
                profile=profile,
            )
            span.set_attribute("agent.task.id", str(result.task_id))
            error = result.termination_reason or None
            mark_span_status(
                span,
                success=not bool(error),
                output={
                    "task_id": str(result.task_id),
                    "status": result.status,
                    "termination_reason": result.termination_reason,
                    "replan_count": result.replan_count,
                    "tool_calls": [
                        item.get("tool_name")
                        for item in result.tool_trace
                    ],
                    "source_count": len(result.sources),
                },
                error=error,
                error_type="TerminationReason" if error else None,
            )
            return replace(
                result,
                trace_id=get_current_trace_id(),
            )

