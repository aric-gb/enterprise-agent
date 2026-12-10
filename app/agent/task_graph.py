from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, TypedDict
from uuid import UUID

from langgraph.graph import END, StateGraph
from sqlalchemy.orm import Session

from app.agent.task_schemas import (
    FinalVerification,
    PlanStep,
    TaskPlan,
    TaskStatus,
)
from app.db.models import AgentTask
from app.services.knowledge_service import KnowledgeHit, search_knowledge
from app.services.report_service import generate_ticket_report
from app.services.task_service import (
    create_task,
    finalize_task,
    get_task_for_actor,
    mark_step_retrying,
    mark_step_running,
    save_plan,
    save_step_result,
)
from app.services.ticket_analysis_service import (
    TicketAnalysisPermissionError,
    aggregate_tickets,
    detect_recurring_issues,
    list_recent_tickets,
)

KnowledgeRetriever = Callable[..., list[KnowledgeHit]]
DEFAULT_DEADLINE_SECONDS = 60
MAX_TASK_STEPS = 8
RECURRING_THRESHOLD = 2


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
    started_at: float
    deadline_seconds: int
    tool_trace: list[dict[str, Any]]
    sources: list[dict[str, Any]]
    report_markdown: str
    verification: dict[str, Any]
    termination_reason: str


@dataclass(frozen=True)
class ComplexTaskResult:
    task_id: UUID
    status: str
    objective: str
    plan: dict[str, Any] | None
    report_markdown: str | None
    verification: dict[str, Any] | None
    termination_reason: str | None
    tool_trace: list[dict[str, Any]] = field(default_factory=list)
    sources: list[dict[str, Any]] = field(default_factory=list)


def build_task_plan(objective: str) -> TaskPlan:
    match = re.search(r"(?:最近|近)\s*(\d+)\s*天", objective)
    analysis_days = int(match.group(1)) if match else 3
    analysis_days = max(1, min(analysis_days, 90))

    return TaskPlan(
        objective=objective,
        analysis_days=analysis_days,
        acceptance_criteria=[
            f"覆盖最近 {analysis_days} 天且符合当前员工权限的工单",
            "完成故障类型聚合",
            "识别出现两次及以上的重复问题",
            "为重复问题检索制度依据，无命中时明确说明",
            "生成 Markdown 报告并通过完整性验证",
        ],
        steps=[
            PlanStep(
                step_id="S1",
                description="查询近期工单",
                tool_name="list_tickets",
            ),
            PlanStep(
                step_id="S2",
                description="按故障类型聚合工单",
                tool_name="aggregate_tickets",
                depends_on=["S1"],
            ),
            PlanStep(
                step_id="S3",
                description="识别重复出现的问题",
                tool_name="detect_recurring_issues",
                depends_on=["S2"],
            ),
            PlanStep(
                step_id="S4",
                description="检索重复问题的相关制度",
                tool_name="search_knowledge",
                depends_on=["S3"],
            ),
            PlanStep(
                step_id="S5",
                description="生成故障分析报告",
                tool_name="generate_report",
                depends_on=["S1", "S2", "S3", "S4"],
            ),
        ],
        deadline_seconds=DEFAULT_DEADLINE_SECONDS,
    )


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


def _execute_search_knowledge(
    db: Session,
    recurring_issues: list[dict[str, Any]],
    retriever: KnowledgeRetriever,
) -> dict[str, Any]:
    issue_evidence: dict[str, list[dict[str, Any]]] = {}
    all_sources: list[dict[str, Any]] = []

    for issue in recurring_issues:
        sample = " ".join(issue.get("sample_titles", [])[:2])
        query = f"{issue['category']} {sample}".strip()
        hits = retriever(
            db,
            query,
            top_k=2,
            minimum_similarity=0.50,
            allowed_access_levels=("internal",),
        )

        serialized_hits = [
            {
                "issue_id": issue["issue_id"],
                "chunk_id": hit.chunk_id,
                "doc_id": hit.doc_id,
                "title": hit.title,
                "version": hit.version,
                "section_path": hit.section_path,
                "similarity": hit.similarity,
            }
            for hit in hits
        ]
        issue_evidence[issue["issue_id"]] = serialized_hits
        all_sources.extend(serialized_hits)

    return {
        "issue_evidence": issue_evidence,
        "sources": all_sources,
    }


def _execute_step(
    db: Session,
    *,
    state: TaskState,
    step: PlanStep,
    retriever: KnowledgeRetriever,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    results = state.get("step_results", {})

    if step.step_id == "S1":
        output = list_recent_tickets(
            db,
            actor_employee_id=state["actor_employee_id"],
            days=state["analysis_days"],
        )
        return output, []

    if step.step_id == "S2":
        tickets = results["S1"]["output"]["tickets"]
        return aggregate_tickets(tickets), []

    if step.step_id == "S3":
        categories = results["S2"]["output"]["categories"]
        return {
            "threshold": RECURRING_THRESHOLD,
            "recurring_issues": detect_recurring_issues(
                categories,
                threshold=RECURRING_THRESHOLD,
            ),
        }, []

    if step.step_id == "S4":
        recurring = results["S3"]["output"]["recurring_issues"]
        search_result = _execute_search_knowledge(
            db,
            recurring,
            retriever,
        )
        return search_result, search_result["sources"]

    if step.step_id == "S5":
        ticket_data = results["S1"]["output"]
        aggregation = results["S2"]["output"]
        recurring = results["S3"]["output"]["recurring_issues"]
        evidence = results["S4"]["output"]["issue_evidence"]
        flattened_evidence = [
            item
            for issue_items in evidence.values()
            for item in issue_items
        ]
        report = generate_ticket_report(
            objective=state["objective"],
            ticket_data=ticket_data,
            aggregation=aggregation,
            recurring_issues=recurring,
            evidence=flattened_evidence,
        )
        return {"report_markdown": report}, flattened_evidence

    raise ValueError(f"步骤没有执行器：{step.step_id}")


def _validate_step_output(
    step_id: str,
    output: dict[str, Any] | None,
) -> list[str]:
    if not isinstance(output, dict):
        return ["步骤输出不是对象"]

    required_keys = {
        "S1": {"days", "period_start", "period_end", "scope", "ticket_count", "tickets"},
        "S2": {"ticket_count", "categories", "status_counts", "priority_counts"},
        "S3": {"threshold", "recurring_issues"},
        "S4": {"issue_evidence", "sources"},
        "S5": {"report_markdown"},
    }
    missing = required_keys[step_id] - set(output)
    issues = [f"缺少字段：{name}" for name in sorted(missing)]

    if step_id == "S1" and output.get("ticket_count") != len(
        output.get("tickets", [])
    ):
        issues.append("ticket_count 与 tickets 数量不一致")

    if step_id == "S5" and not str(output.get("report_markdown", "")).strip():
        issues.append("报告正文为空")

    return issues


def create_task_graph(
    db: Session,
    *,
    knowledge_retriever: KnowledgeRetriever = search_knowledge,
):
    workflow = StateGraph(TaskState)

    def planner_node(state: TaskState) -> dict[str, Any]:
        plan = build_task_plan(state["objective"])
        task_id = UUID(state["task_id"])
        save_plan(db, task_id, plan)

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
            "started_at": time.monotonic(),
            "deadline_seconds": plan.deadline_seconds,
            "tool_trace": [],
            "sources": [],
            "report_markdown": "",
            "verification": {},
            "termination_reason": "",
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
            output, step_sources = _execute_step(
                db,
                state=state,
                step=step,
                retriever=knowledge_retriever,
            )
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
            "arguments": {
                "step_id": step.step_id,
                "analysis_days": state["analysis_days"],
            },
            "result": output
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
            _validate_step_output(step_id, result.get("output"))
            if result["status"] == "succeeded"
            else []
        )

        if result["status"] == "succeeded" and not output_issues:
            completed = [
                *state.get("completed_step_ids", []),
                step_id,
            ]
            return {
                "completed_step_ids": list(dict.fromkeys(completed)),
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

        if plan_step.retryable and retry_count < plan_step.max_retries:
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

        return {
            "status": TaskStatus.FAILED.value,
            "termination_reason": "step_retry_exhausted",
        }

    def route_after_step(
        state: TaskState,
    ) -> Literal["executor", "final_verifier", "fallback"]:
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

    def final_verifier_node(state: TaskState) -> dict[str, Any]:
        plan = _plan_from_state(state)
        completed = set(state.get("completed_step_ids", []))
        expected = {step.step_id for step in plan.steps}
        issues: list[str] = []

        if completed != expected:
            issues.append(
                f"未完成步骤：{sorted(expected - completed)}"
            )

        report = state.get("report_markdown", "")
        if not report.strip():
            report = state["step_results"]["S5"]["output"]["report_markdown"]

        if "# IT 故障分析报告" not in report:
            issues.append("报告缺少标准标题")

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
            report_markdown=report,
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

    workflow.add_node("planner", planner_node)
    workflow.add_node("executor", executor_node)
    workflow.add_node("step_verifier", step_verifier_node)
    workflow.add_node("final_verifier", final_verifier_node)
    workflow.add_node("fallback", fallback_node)

    workflow.set_entry_point("planner")
    workflow.add_edge("planner", "executor")
    workflow.add_edge("executor", "step_verifier")
    workflow.add_conditional_edges(
        "step_verifier",
        route_after_step,
        {
            "executor": "executor",
            "final_verifier": "final_verifier",
            "fallback": "fallback",
        },
    )
    workflow.add_edge("final_verifier", END)
    workflow.add_edge("fallback", END)

    return workflow.compile()


def run_complex_task(
    db: Session,
    *,
    objective: str,
    actor_employee_id: int,
    session_id: UUID | None = None,
    knowledge_retriever: KnowledgeRetriever = search_knowledge,
) -> ComplexTaskResult:
    task = create_task(
        db,
        objective=objective,
        actor_employee_id=actor_employee_id,
        session_id=session_id,
    )
    graph = create_task_graph(
        db,
        knowledge_retriever=knowledge_retriever,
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
        "tool_trace": [],
        "sources": [],
        "report_markdown": "",
        "verification": {},
        "termination_reason": "",
    }
    result = graph.invoke(
        state,
        config={"recursion_limit": 20},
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
        tool_trace=list(result.get("tool_trace", [])),
        sources=list(result.get("sources", [])),
    )

