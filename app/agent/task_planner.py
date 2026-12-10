from __future__ import annotations

import json
import re
from typing import Any

from pydantic import ValidationError

from app.agent.task_schemas import PlanStep, ReplanResult, TaskPlan
from app.llm.client import LLMClient
from app.tools.capability_registry import capability_catalog

REFERENCE_PATTERN = re.compile(
    r"^steps\.(S\d+)\.output(?:\.[A-Za-z0-9_.-]+)?$"
)
REPORT_REQUEST_TERMS = (
    "报告",
    "导出",
    "文档",
    "markdown",
    "总结成",
    "分析成",
)


def objective_requests_report(objective: str) -> bool:
    lowered = objective.lower()
    return any(term in lowered for term in REPORT_REQUEST_TERMS)


def normalize_plan_for_objective(plan: TaskPlan) -> TaskPlan:
    if objective_requests_report(plan.objective):
        return plan

    drop_ids = {
        step.step_id
        for step in plan.steps
        if step.tool_name == "generate_report"
    }
    changed = bool(drop_ids)

    while changed:
        changed = False
        for step in plan.steps:
            if (
                step.step_id not in drop_ids
                and set(step.depends_on) & drop_ids
            ):
                drop_ids.add(step.step_id)
                changed = True

    steps = [
        step for step in plan.steps if step.step_id not in drop_ids
    ]
    if not steps:
        return plan

    acceptance_criteria = [
        item
        for item in plan.acceptance_criteria
        if "报告" not in item and "markdown" not in item.lower()
    ]
    return plan.model_copy(
        update={
            "steps": steps,
            "acceptance_criteria": acceptance_criteria or ["返回查询结果"],
        }
    )


def build_default_task_plan(objective: str) -> TaskPlan:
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
                arguments={"days": analysis_days},
                acceptance_criteria=["返回工单列表、时间范围和权限范围"],
            ),
            PlanStep(
                step_id="S2",
                description="按故障类型聚合工单",
                tool_name="aggregate_tickets",
                arguments={
                    "tickets": {
                        "ref": "steps.S1.output.tickets",
                    }
                },
                depends_on=["S1"],
                acceptance_criteria=["返回故障类型、状态和优先级统计"],
            ),
            PlanStep(
                step_id="S3",
                description="识别重复出现的问题",
                tool_name="detect_recurring_issues",
                arguments={
                    "categories": {
                        "ref": "steps.S2.output.categories",
                    },
                    "threshold": 2,
                },
                depends_on=["S2"],
                acceptance_criteria=["返回达到阈值的重复问题"],
            ),
            PlanStep(
                step_id="S4",
                description="检索重复问题的相关制度",
                tool_name="search_knowledge",
                arguments={
                    "recurring_issues": {
                        "ref": "steps.S3.output.recurring_issues",
                    }
                },
                depends_on=["S3"],
                acceptance_criteria=["返回每个重复问题的知识证据或空结果"],
            ),
            PlanStep(
                step_id="S5",
                description="生成故障分析报告",
                tool_name="generate_report",
                arguments={
                    "objective": {
                        "ref": "objective",
                    },
                    "ticket_data": {
                        "ref": "steps.S1.output",
                    },
                    "aggregation": {
                        "ref": "steps.S2.output",
                    },
                    "recurring_issues": {
                        "ref": "steps.S3.output.recurring_issues",
                    },
                    "evidence": {
                        "ref": "steps.S4.output.sources",
                    },
                },
                depends_on=["S1", "S2", "S3", "S4"],
                acceptance_criteria=["生成包含统计、重复问题、来源和局限的报告"],
            ),
        ],
        deadline_seconds=60,
    )


def _extract_json_object(content: str) -> str:
    stripped = content.strip()

    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)

    start = stripped.find("{")
    end = stripped.rfind("}")

    if start < 0 or end < start:
        raise ValueError("Planner 响应中没有 JSON 对象")

    return stripped[start : end + 1]


def _iter_references(value: Any):
    if isinstance(value, dict):
        if set(value) == {"ref"}:
            yield str(value["ref"])
            return

        for child in value.values():
            yield from _iter_references(child)
    elif isinstance(value, list):
        for child in value:
            yield from _iter_references(child)


def validate_plan_for_registry(plan: TaskPlan) -> None:
    catalog = {
        item["name"]
        for item in capability_catalog()
    }
    step_positions = {
        step.step_id: index
        for index, step in enumerate(plan.steps)
    }

    if len(plan.steps) > 8:
        raise ValueError("计划步骤不能超过 8 个")

    for step in plan.steps:
        if step.tool_name not in catalog:
            raise ValueError(f"工具未注册：{step.tool_name}")

        for reference in _iter_references(step.arguments):
            if reference == "objective":
                continue

            match = REFERENCE_PATTERN.match(reference)
            if match is None:
                raise ValueError(f"非法引用：{reference}")

            referenced_step = match.group(1)
            if referenced_step not in step_positions:
                raise ValueError(f"引用不存在的步骤：{reference}")

            if step_positions[referenced_step] >= step_positions[step.step_id]:
                raise ValueError(f"不能引用未来步骤：{reference}")

            if referenced_step not in step.depends_on:
                raise ValueError(
                    f"{step.step_id} 引用 {referenced_step}，"
                    "但未声明依赖"
                )


def _planner_prompt(
    objective: str,
    *,
    previous_error: str | None = None,
) -> str:
    catalog = capability_catalog()
    schema_example = {
        "objective": objective,
        "analysis_days": 3,
        "acceptance_criteria": ["可验证的完成条件"],
        "steps": [
            {
                "step_id": "S1",
                "description": "步骤描述",
                "tool_name": "list_tickets",
                "arguments": {"days": 3},
                "depends_on": [],
                "acceptance_criteria": ["本步骤完成条件"],
                "retryable": True,
                "max_retries": 1,
            }
        ],
        "deadline_seconds": 60,
    }

    prompt = f"""
你是企业 IT 服务台的受控任务 Planner。请把用户目标拆成 1 到 8 个有依赖关系的步骤。

只能使用以下工具，禁止发明工具：
{json.dumps(catalog, ensure_ascii=False, indent=2)}

参数引用规则：
- 使用 {{"ref": "steps.S1.output.tickets"}} 引用前面步骤的输出。
- 工具目录中的 output_example 展示每个工具输出的真实结构。
- generate_report 的 evidence 参数必须是列表；使用 search_knowledge 时应引用 steps.Sx.output.sources。
- 引用某步骤时，必须在 depends_on 中声明该步骤。
- 生成报告的 objective 使用 {{"ref": "objective"}}。
- 只有用户明确要求“报告、导出、文档或 Markdown”时才使用 generate_report。
- 步骤只能依赖或引用更早的步骤。

用户目标：
{objective}

仅输出一个 JSON 对象，不要 Markdown，不要解释。JSON 格式参考：
{json.dumps(schema_example, ensure_ascii=False, indent=2)}
""".strip()

    if previous_error:
        prompt += (
            "\n\n上一版计划校验失败，错误如下，请修复并只返回完整 JSON：\n"
            + previous_error
        )

    return prompt


def generate_plan(
    planner_client: LLMClient | None,
    objective: str,
    *,
    max_attempts: int = 2,
) -> TaskPlan:
    if planner_client is None:
        return normalize_plan_for_objective(
            build_default_task_plan(objective)
        )

    if not 1 <= max_attempts <= 2:
        raise ValueError("max_attempts 必须在 1 到 2 之间")

    previous_error: str | None = None

    for _ in range(max_attempts):
        try:
            response = planner_client.complete(
                [
                    {
                        "role": "user",
                        "content": _planner_prompt(
                            objective,
                            previous_error=previous_error,
                        ),
                    }
                ],
                temperature=0.0,
            )
        except Exception as exc:
            previous_error = f"Planner 调用失败：{exc}"
            break

        content = response.choices[0].message.content

        try:
            payload = json.loads(_extract_json_object(content or ""))
            payload["objective"] = objective
            plan = TaskPlan.model_validate(payload)
            validate_plan_for_registry(plan)
            return normalize_plan_for_objective(plan)
        except (ValueError, ValidationError, json.JSONDecodeError) as exc:
            previous_error = str(exc)

    return normalize_plan_for_objective(
        build_default_task_plan(objective)
    )


def generate_replan(
    planner_client: LLMClient | None,
    *,
    objective: str,
    completed_steps: list[dict[str, Any]],
    failed_step: dict[str, Any],
    error: str,
) -> ReplanResult | None:
    if planner_client is None:
        return None

    prompt = f"""
你是任务重规划器。只允许修改尚未完成的步骤。
不要改变用户目标，不要增加权限，不要使用以下目录之外的工具。

可用工具：
{json.dumps(capability_catalog(), ensure_ascii=False, indent=2)}

用户目标：
{objective}

已完成步骤：
{json.dumps(completed_steps, ensure_ascii=False, indent=2)}

失败步骤：
{json.dumps(failed_step, ensure_ascii=False, indent=2)}

错误：
{error}

请返回 JSON：
{{"reason": "重规划原因", "steps": [PlanStep 数组]}}
只返回替换剩余步骤，不要重复已完成步骤。
""".strip()

    try:
        response = planner_client.complete(
            [{"role": "user", "content": prompt}],
            temperature=0.0,
        )
    except Exception:
        return None
    content = response.choices[0].message.content

    try:
        payload = json.loads(_extract_json_object(content or ""))
        result = ReplanResult.model_validate(payload)
        if not objective_requests_report(objective):
            steps = [
                step
                for step in result.steps
                if step.tool_name != "generate_report"
            ]
            if not steps:
                return None
            result = ReplanResult(reason=result.reason, steps=steps)
        return result
    except (ValueError, ValidationError, json.JSONDecodeError):
        return None

