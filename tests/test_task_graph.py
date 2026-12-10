import json
from types import SimpleNamespace
from uuid import UUID

import pytest
from sqlalchemy import select

from app.agent import generic_task_graph
from app.agent.generic_task_graph import run_complex_task
from app.agent.task_planner import (
    build_default_task_plan,
    generate_plan,
    normalize_plan_for_objective,
)
from app.agent.task_schemas import PlanStep, TaskPlan
from app.db.models import AgentTask, Employee
from app.db.session import SessionLocal
from app.services.knowledge_service import KnowledgeHit
from app.tools.capability_registry import CapabilityResult
from app.tools.capability_registry import GenerateReportInput

OBJECTIVE = (
    "检查最近30天的 IT 故障工单，找出重复出现的问题，"
    "查询相关制度并生成故障分析报告"
)


def test_plan_omits_report_when_user_did_not_request_one() -> None:
    plan = normalize_plan_for_objective(
        build_default_task_plan(
            "查询我的部门人员和工单，按创建时间排序并分类"
        )
    )

    assert all(
        step.tool_name != "generate_report"
        for step in plan.steps
    )


def fake_knowledge(*args, **kwargs) -> list[KnowledgeHit]:
    return [
        KnowledgeHit(
            chunk_id="kb-network-vpn-001:test",
            doc_id="kb-network-vpn-001",
            title="VPN 无法连接处理规范",
            version="1.0",
            section_path="VPN 无法连接处理规范 > 4. 排查与处理流程",
            content="检查网络、认证和设备时间。",
            access_level="internal",
            similarity=0.82,
        )
    ]


class StaticPlannerClient:
    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.calls = 0

    def complete(self, messages, *, tools=None, temperature=0.1):
        self.calls += 1
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(
                            self.payload,
                            ensure_ascii=False,
                        )
                    )
                )
            ]
        )


def get_manager_id() -> int:
    with SessionLocal() as db:
        manager_id = db.scalar(
            select(Employee.id).where(Employee.name == "李伟")
        )
    assert manager_id is not None
    return manager_id


def cleanup_task(task_id: UUID) -> None:
    with SessionLocal() as db:
        task = db.get(AgentTask, task_id)
        if task is not None:
            db.delete(task)
            db.commit()


def test_complex_task_executes_and_verifies_report() -> None:
    task_id: UUID | None = None

    try:
        with SessionLocal() as db:
            result = run_complex_task(
                db,
                objective=OBJECTIVE,
                actor_employee_id=get_manager_id(),
                knowledge_retriever=fake_knowledge,
            )
        task_id = result.task_id

        assert result.status == "completed"
        assert result.report_markdown is not None
        assert "# IT 故障分析报告" in result.report_markdown
        assert len(result.plan["steps"]) == 5
        assert result.verification["passed"] is True
        assert result.sources
        assert len(result.tool_trace) == 5

        with SessionLocal() as db:
            task = db.get(AgentTask, result.task_id)
            assert task is not None
            assert len(task.steps) == 5
            assert all(step.status == "succeeded" for step in task.steps)

    finally:
        if task_id:
            cleanup_task(task_id)


def test_failed_step_is_retried_once(monkeypatch) -> None:
    original_execute_capability = generic_task_graph.execute_capability
    attempts = {"S1": 0}

    def flaky_execute_capability(context, *, tool_name, arguments):
        if tool_name == "list_tickets":
            attempts["S1"] += 1
            if attempts["S1"] == 1:
                raise RuntimeError("transient failure")
        return original_execute_capability(
            context,
            tool_name=tool_name,
            arguments=arguments,
        )

    monkeypatch.setattr(
        generic_task_graph,
        "execute_capability",
        flaky_execute_capability,
    )

    task_id: UUID | None = None

    try:
        with SessionLocal() as db:
            result = run_complex_task(
                db,
                objective=OBJECTIVE,
                actor_employee_id=get_manager_id(),
                knowledge_retriever=fake_knowledge,
            )
        task_id = result.task_id

        assert result.status == "completed"
        assert attempts["S1"] == 2

        with SessionLocal() as db:
            task = db.get(AgentTask, result.task_id)
            assert task is not None
            first_step = next(
                step for step in task.steps if step.step_id == "S1"
            )
            assert first_step.retry_count == 1

    finally:
        if task_id:
            cleanup_task(task_id)


def test_invalid_report_fails_final_verification(monkeypatch) -> None:
    original_execute_capability = generic_task_graph.execute_capability

    def broken_report_capability(context, *, tool_name, arguments):
        if tool_name == "generate_report":
            return CapabilityResult(
                output={"report_markdown": ""},
                sources=[],
            )
        return original_execute_capability(
            context,
            tool_name=tool_name,
            arguments=arguments,
        )

    monkeypatch.setattr(
        generic_task_graph,
        "execute_capability",
        broken_report_capability,
    )

    task_id: UUID | None = None

    try:
        with SessionLocal() as db:
            result = run_complex_task(
                db,
                objective=OBJECTIVE,
                actor_employee_id=get_manager_id(),
                knowledge_retriever=fake_knowledge,
            )
        task_id = result.task_id

        assert result.status == "failed"
        assert result.report_markdown is None
        assert result.termination_reason == "step_retry_exhausted"

    finally:
        if task_id:
            cleanup_task(task_id)


def test_planner_rejects_unknown_tool_and_falls_back() -> None:
    invalid_plan = TaskPlan(
        objective=OBJECTIVE,
        analysis_days=30,
        acceptance_criteria=["生成报告"],
        steps=[
            PlanStep(
                step_id="S1",
                description="执行未注册工具",
                tool_name="delete_all_tickets",
                arguments={},
            )
        ],
    )
    client = StaticPlannerClient(
        invalid_plan.model_dump(mode="json")
    )

    plan = generate_plan(client, OBJECTIVE)

    assert client.calls == 2
    assert all(
        step.tool_name in {
            "list_tickets",
            "aggregate_tickets",
            "detect_recurring_issues",
            "search_knowledge",
            "generate_report",
        }
        for step in plan.steps
    )


def test_report_input_unwraps_search_output_sources() -> None:
    parsed = GenerateReportInput.model_validate(
        {
            "objective": "生成报告",
            "ticket_data": {},
            "aggregation": {},
            "recurring_issues": [],
            "evidence": {
                "issue_evidence": {},
                "sources": [
                    {
                        "doc_id": "doc-1",
                    }
                ],
            },
        }
    )

    assert parsed.evidence == [{"doc_id": "doc-1"}]


def test_runtime_failure_triggers_replanning(monkeypatch) -> None:
    class ReplanningClient:
        def complete(self, messages, *, tools=None, temperature=0.1):
            prompt = str(messages[0]["content"])

            if "任务重规划器" in prompt:
                payload = {
                    "reason": "聚合工具不可用，改为直接基于原始工单生成报告",
                    "steps": [
                        {
                            "step_id": "S4",
                            "description": "检索制度证据",
                            "tool_name": "search_knowledge",
                            "arguments": {"recurring_issues": []},
                            "depends_on": ["S1"],
                            "acceptance_criteria": ["返回证据列表"],
                        },
                        {
                            "step_id": "S5",
                            "description": "生成降级故障分析报告",
                            "tool_name": "generate_report",
                            "arguments": {
                                "objective": {"ref": "objective"},
                                "ticket_data": {
                                    "ref": "steps.S1.output"
                                },
                                "aggregation": {
                                    "ticket_count": 1,
                                    "categories": [],
                                    "status_counts": {},
                                    "priority_counts": {},
                                },
                                "recurring_issues": [],
                                "evidence": {
                                    "ref": "steps.S4.output.sources"
                                },
                            },
                            "depends_on": ["S1", "S4"],
                            "acceptance_criteria": ["生成报告"],
                        },
                    ],
                }
            else:
                payload = build_default_task_plan(
                    OBJECTIVE
                ).model_dump(mode="json")

            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=json.dumps(
                                payload,
                                ensure_ascii=False,
                            )
                        )
                    )
                ]
            )

    original_execute_capability = generic_task_graph.execute_capability

    def failing_aggregate(context, *, tool_name, arguments):
        if tool_name == "aggregate_tickets":
            raise RuntimeError("aggregate unavailable")
        return original_execute_capability(
            context,
            tool_name=tool_name,
            arguments=arguments,
        )

    monkeypatch.setattr(
        generic_task_graph,
        "execute_capability",
        failing_aggregate,
    )

    task_id: UUID | None = None

    try:
        with SessionLocal() as db:
            result = run_complex_task(
                db,
                objective=OBJECTIVE,
                actor_employee_id=get_manager_id(),
                planner_client=ReplanningClient(),
                knowledge_retriever=fake_knowledge,
            )
        task_id = result.task_id

        assert result.status == "completed"
        assert result.replan_count == 1
        assert result.verification["passed"] is True
        assert [step["step_id"] for step in result.plan["steps"]] == [
            "S1",
            "S4",
            "S5",
        ]

    finally:
        if task_id:
            cleanup_task(task_id)


def test_dynamic_plan_answers_department_employee_ticket_query() -> None:
    objective = (
        "查询我的部门人员以及他们的工单，"
        "按照创建时间倒序排列并按员工和类型分类"
    )
    plan = {
        "objective": objective,
        "analysis_days": 30,
        "acceptance_criteria": [
            "返回本部门全部员工",
            "返回员工工单并按创建时间倒序",
            "按员工和故障类型分类",
        ],
        "steps": [
            {
                "step_id": "S1",
                "description": "查询本部门员工",
                "tool_name": "list_department_employees",
                "arguments": {},
                "depends_on": [],
                "acceptance_criteria": ["返回员工列表"],
            },
            {
                "step_id": "S2",
                "description": "查询这些员工的工单",
                "tool_name": "list_tickets",
                "arguments": {
                    "days": 30,
                    "employee_ids": {
                        "ref": "steps.S1.output.employee_ids"
                    },
                    "sort_by": "created_at",
                    "sort_order": "desc",
                },
                "depends_on": ["S1"],
                "acceptance_criteria": ["工单按创建时间倒序"],
            },
            {
                "step_id": "S3",
                "description": "按员工和故障类型聚合",
                "tool_name": "aggregate_tickets",
                "arguments": {
                    "tickets": {
                        "ref": "steps.S2.output.tickets"
                    },
                    "employees": {
                        "ref": "steps.S1.output.employees"
                    },
                    "group_by": ["employee", "category"],
                    "sort_by": "count",
                    "sort_order": "desc",
                },
                "depends_on": ["S1", "S2"],
                "acceptance_criteria": ["返回员工与分类聚合结果"],
            },
        ],
        "deadline_seconds": 60,
    }
    client = StaticPlannerClient(plan)
    task_id: UUID | None = None

    try:
        with SessionLocal() as db:
            result = run_complex_task(
                db,
                objective=objective,
                actor_employee_id=get_manager_id(),
                planner_client=client,
                knowledge_retriever=fake_knowledge,
            )
        task_id = result.task_id

        assert result.status == "completed"
        assert result.report_markdown
        assert "# 复杂任务执行结果" in result.report_markdown
        assert "张三" in result.report_markdown
        assert "数据库与数据" in result.report_markdown
        assert [step["step_id"] for step in result.plan["steps"]] == [
            "S1",
            "S2",
            "S3",
        ]

    finally:
        if task_id:
            cleanup_task(task_id)

