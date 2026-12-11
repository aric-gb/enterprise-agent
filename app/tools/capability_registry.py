from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from app.observability import agent_span, mark_span_status
from app.services.knowledge_service import KnowledgeHit, search_knowledge
from app.services.report_service import generate_ticket_report
from app.services.ticket_analysis_service import (
    aggregate_tickets,
    detect_recurring_issues,
    list_department_employees,
    list_recent_tickets,
)
from app.tools.execution import ToolTimeoutError, run_with_timeout
from app.tools.registry import ToolExecutionError


class ListTicketsInput(BaseModel):
    days: int = Field(ge=1, le=90)
    employee_ids: list[int] | None = None
    statuses: list[
        Literal[
            "pending",
            "in_progress",
            "resolved",
            "rejected",
            "closed",
        ]
    ] | None = None
    priorities: list[
        Literal["low", "medium", "high", "critical"]
    ] | None = None
    sort_by: Literal[
        "created_at",
        "priority",
        "status",
        "employee",
        "category",
    ] = "created_at"
    sort_order: Literal["asc", "desc"] = "desc"
    limit: int = Field(default=100, ge=1, le=500)


class EmptyInput(BaseModel):
    pass


class AggregateTicketsInput(BaseModel):
    tickets: list[dict[str, Any]]
    group_by: list[
        Literal[
            "employee",
            "category",
            "status",
            "priority",
            "department",
        ]
    ] = ["category"]
    employees: list[dict[str, Any]] | None = None
    sort_by: Literal[
        "count",
        "max_priority",
        "employee",
        "category",
        "status",
        "priority",
        "department",
    ] = "count"
    sort_order: Literal["asc", "desc"] = "desc"


class DetectRecurringInput(BaseModel):
    categories: list[dict[str, Any]]
    threshold: int = Field(default=2, ge=2, le=10)


class SearchKnowledgeInput(BaseModel):
    recurring_issues: list[dict[str, Any]]


class GenerateReportInput(BaseModel):
    objective: str
    ticket_data: dict[str, Any]
    aggregation: dict[str, Any]
    recurring_issues: list[dict[str, Any]]
    evidence: list[dict[str, Any]]
    department_employees: list[dict[str, Any]] = Field(
        default_factory=list
    )

    @field_validator("evidence", mode="before")
    @classmethod
    def unwrap_evidence_sources(cls, value: Any) -> Any:
        if isinstance(value, dict) and isinstance(value.get("sources"), list):
            return value["sources"]
        return value


@dataclass(frozen=True)
class CapabilityContext:
    db: Session
    actor_employee_id: int
    knowledge_retriever: Callable[..., list[KnowledgeHit]] = search_knowledge


@dataclass(frozen=True)
class CapabilityResult:
    output: dict[str, Any]
    sources: list[dict[str, Any]]


@dataclass(frozen=True)
class CapabilitySpec:
    name: str
    description: str
    input_model: type[BaseModel]
    output_required_keys: tuple[str, ...]
    output_example: dict[str, Any]
    read_only: bool
    retryable: bool
    timeout_seconds: float | None
    handler: Callable[[CapabilityContext, BaseModel], CapabilityResult]


def _list_tickets_handler(
    context: CapabilityContext,
    input_data: ListTicketsInput,
) -> CapabilityResult:
    output = list_recent_tickets(
        context.db,
        actor_employee_id=context.actor_employee_id,
        days=input_data.days,
        employee_ids=input_data.employee_ids,
        statuses=input_data.statuses,
        priorities=input_data.priorities,
        sort_by=input_data.sort_by,
        sort_order=input_data.sort_order,
        limit=input_data.limit,
    )
    return CapabilityResult(output=output, sources=[])


def _list_department_employees_handler(
    context: CapabilityContext,
    input_data: EmptyInput,
) -> CapabilityResult:
    return CapabilityResult(
        output=list_department_employees(
            context.db,
            actor_employee_id=context.actor_employee_id,
        ),
        sources=[],
    )


def _aggregate_tickets_handler(
    context: CapabilityContext,
    input_data: AggregateTicketsInput,
) -> CapabilityResult:
    return CapabilityResult(
        output=aggregate_tickets(
            input_data.tickets,
            group_by=input_data.group_by,
            employees=input_data.employees,
            sort_by=input_data.sort_by,
            sort_order=input_data.sort_order,
        ),
        sources=[],
    )


def _detect_recurring_handler(
    context: CapabilityContext,
    input_data: DetectRecurringInput,
) -> CapabilityResult:
    return CapabilityResult(
        output={
            "threshold": input_data.threshold,
            "recurring_issues": detect_recurring_issues(
                input_data.categories,
                threshold=input_data.threshold,
            ),
        },
        sources=[],
    )


def _search_knowledge_handler(
    context: CapabilityContext,
    input_data: SearchKnowledgeInput,
) -> CapabilityResult:
    issue_evidence: dict[str, list[dict[str, Any]]] = {}
    all_sources: list[dict[str, Any]] = []

    for issue in input_data.recurring_issues:
        sample = " ".join(issue.get("sample_titles", [])[:2])
        query = f"{issue['category']} {sample}".strip()
        hits = context.knowledge_retriever(
            context.db,
            query,
            top_k=2,
            minimum_similarity=0.50,
            allowed_access_levels=("internal",),
        )
        serialized = [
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
        issue_evidence[issue["issue_id"]] = serialized
        all_sources.extend(serialized)

    return CapabilityResult(
        output={
            "issue_evidence": issue_evidence,
            "sources": all_sources,
        },
        sources=all_sources,
    )


def _generate_report_handler(
    context: CapabilityContext,
    input_data: GenerateReportInput,
) -> CapabilityResult:
    report = generate_ticket_report(
        objective=input_data.objective,
        ticket_data=input_data.ticket_data,
        aggregation=input_data.aggregation,
        recurring_issues=input_data.recurring_issues,
        evidence=input_data.evidence,
        department_employees=input_data.department_employees,
    )
    return CapabilityResult(
        output={"report_markdown": report},
        sources=input_data.evidence,
    )


CAPABILITY_REGISTRY: dict[str, CapabilitySpec] = {
    "list_department_employees": CapabilitySpec(
        name="list_department_employees",
        description="按当前员工权限查询本人或本部门员工列表",
        input_model=EmptyInput,
        output_required_keys=(
            "scope",
            "department",
            "employee_ids",
            "employees",
        ),
        output_example={
            "scope": "department",
            "department": "研发部",
            "employee_ids": [1, 2],
            "employees": [],
        },
        read_only=True,
        retryable=True,
        timeout_seconds=None,
        handler=_list_department_employees_handler,
    ),
    "list_tickets": CapabilitySpec(
        name="list_tickets",
        description="查询当前员工权限范围内最近 N 天的工单",
        input_model=ListTicketsInput,
        output_required_keys=(
            "days",
            "period_start",
            "period_end",
            "scope",
            "ticket_count",
            "tickets",
            "filters",
        ),
        output_example={
            "days": 30,
            "period_start": "2026-12-01T00:00:00+00:00",
            "period_end": "2026-12-07T00:00:00+00:00",
            "scope": "department",
            "ticket_count": 2,
            "tickets": [],
            "filters": {
                "employee_ids": [],
                "statuses": [],
                "priorities": [],
                "sort_by": "created_at",
                "sort_order": "desc",
                "limit": 100,
            },
        },
        read_only=True,
        retryable=True,
        timeout_seconds=None,
        handler=_list_tickets_handler,
    ),
    "aggregate_tickets": CapabilitySpec(
        name="aggregate_tickets",
        description="按故障类型、状态和优先级聚合工单",
        input_model=AggregateTicketsInput,
        output_required_keys=(
            "ticket_count",
            "group_by",
            "groups",
            "categories",
            "status_counts",
            "priority_counts",
        ),
        output_example={
            "ticket_count": 2,
            "group_by": ["employee", "category"],
            "groups": [],
            "categories": [],
            "status_counts": {},
            "priority_counts": {},
        },
        read_only=True,
        retryable=True,
        timeout_seconds=None,
        handler=_aggregate_tickets_handler,
    ),
    "detect_recurring_issues": CapabilitySpec(
        name="detect_recurring_issues",
        description="识别出现次数达到阈值的重复故障类型",
        input_model=DetectRecurringInput,
        output_required_keys=("threshold", "recurring_issues"),
        output_example={
            "threshold": 2,
            "recurring_issues": [],
        },
        read_only=True,
        retryable=True,
        timeout_seconds=None,
        handler=_detect_recurring_handler,
    ),
    "search_knowledge": CapabilitySpec(
        name="search_knowledge",
        description="为重复问题检索相关制度证据",
        input_model=SearchKnowledgeInput,
        output_required_keys=("issue_evidence", "sources"),
        output_example={
            "issue_evidence": {},
            "sources": [],
        },
        read_only=True,
        retryable=True,
        timeout_seconds=None,
        handler=_search_knowledge_handler,
    ),
    "generate_report": CapabilitySpec(
        name="generate_report",
        description="基于工单分析结果和制度证据生成 Markdown 报告",
        input_model=GenerateReportInput,
        output_required_keys=("report_markdown",),
        output_example={
            "report_markdown": "# IT 故障分析报告",
        },
        read_only=True,
        retryable=True,
        timeout_seconds=None,
        handler=_generate_report_handler,
    ),
}


def capability_catalog() -> list[dict[str, Any]]:
    return [
        {
            "name": capability.name,
            "description": capability.description,
            "input_schema": capability.input_model.model_json_schema(),
            "output_example": capability.output_example,
            "read_only": capability.read_only,
            "retryable": capability.retryable,
        }
        for capability in CAPABILITY_REGISTRY.values()
    ]


def _execute_capability_impl(
    context: CapabilityContext,
    *,
    tool_name: str,
    arguments: dict[str, Any],
) -> CapabilityResult:
    capability = CAPABILITY_REGISTRY.get(tool_name)

    if capability is None:
        raise ValueError(f"未注册工具：{tool_name}")

    validated = capability.input_model.model_validate(arguments)
    result = capability.handler(context, validated)

    missing = set(capability.output_required_keys) - set(result.output)
    if missing:
        raise ValueError(
            f"{tool_name} 输出缺少字段：{sorted(missing)}"
        )

    return result


def execute_capability(
    context: CapabilityContext,
    *,
    tool_name: str,
    arguments: dict[str, Any],
) -> CapabilityResult:
    with agent_span(
        f"tool.{tool_name}",
        node_name="executor",
        tool_name=tool_name,
        input_data={
            "arguments": arguments,
            "actor_employee_id": context.actor_employee_id,
        },
        input_max_chars=16_000,
    ) as span:
        capability = CAPABILITY_REGISTRY.get(tool_name)
        try:
            result = run_with_timeout(
                lambda: _execute_capability_impl(
                    context,
                    tool_name=tool_name,
                    arguments=arguments,
                ),
                timeout_seconds=(
                    capability.timeout_seconds
                    if capability is not None
                    else None
                ),
                tool_name=tool_name,
            )
        except ToolTimeoutError as exc:
            mark_span_status(
                span,
                success=False,
                error=str(exc),
                error_type="tool_timeout",
            )
            raise ToolExecutionError(
                "tool_timeout",
                str(exc),
            ) from exc
        mark_span_status(
            span,
            success=True,
            output={
                "output": result.output,
                "source_count": len(result.sources),
                "source_doc_ids": [
                    source.get("doc_id")
                    for source in result.sources
                    if source.get("doc_id")
                ],
            },
        )
        return result
