from __future__ import annotations

from typing import Any


def _format_counts(counts: dict[str, int]) -> str:
    if not counts:
        return "无"

    return "、".join(f"{key} {value} 张" for key, value in sorted(counts.items()))


def generate_ticket_report(
    *,
    objective: str,
    ticket_data: dict[str, Any],
    aggregation: dict[str, Any],
    recurring_issues: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
    department_employees: list[dict[str, Any]] | None = None,
) -> str:
    period_start = str(ticket_data["period_start"])[:10]
    period_end = str(ticket_data["period_end"])[:10]
    scope_labels = {
        "self": "本人",
        "department": "本部门",
        "all": "全部员工",
    }
    scope = scope_labels.get(str(ticket_data["scope"]), str(ticket_data["scope"]))

    lines = [
        "# IT 故障分析报告",
        "",
        f"**任务目标：** {objective}",
        f"**数据范围：** {period_start} 至 {period_end}",
        f"**权限范围：** {scope}",
        f"**工单总数：** {ticket_data['ticket_count']}",
        "",
        "## 1. 工单统计",
        "",
        f"- 状态分布：{_format_counts(aggregation['status_counts'])}",
        f"- 优先级分布：{_format_counts(aggregation['priority_counts'])}",
        "",
    ]

    tickets = ticket_data.get("tickets", [])
    if tickets:
        lines.extend(
            [
                "### 1.1 工单明细",
                "",
                "| 工单编号 | 员工 | 类型 | 优先级 | 状态 | 创建时间 |",
                "|---|---|---|---|---|---|",
            ]
        )
        for ticket in tickets:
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
        lines.append("")
    else:
        lines.extend(["### 1.1 工单明细", "", "无工单。", ""])

    lines.extend(["## 2. 故障类型分布", ""])

    if aggregation["categories"]:
        for category in aggregation["categories"]:
            lines.append(
                f"- **{category['category']}**："
                f"{category['count']} 张；"
                f"最高优先级 `{category['max_priority']}`"
            )
    else:
        lines.append("当前时间范围内没有工单。")

    next_section = 3
    group_fields = aggregation.get("group_by", ["category"])
    if group_fields != ["category"]:
        lines.extend(
            [
                "",
                f"## {next_section}. 分组分析",
                "",
            ]
        )
        header = " | ".join(group_fields) + " | 工单数"
        separator = " | ".join("---" for _ in group_fields) + " | ---"
        lines.extend([f"| {header} |", f"| {separator} |"])

        for group in aggregation.get("groups", []):
            values = [
                str(group.get("group_values", {}).get(field, "") or "未分配")
                for field in group_fields
            ]
            lines.append("| " + " | ".join([*values, str(group["count"])]) + " |")

        if department_employees:
            lines.extend(
                [
                    "",
                    f"- 部门人员覆盖：{len(department_employees)} 人",
                ]
            )
        next_section += 1

    lines.extend(["", f"## {next_section}. 重复问题", ""])
    next_section += 1

    if recurring_issues:
        for issue in recurring_issues:
            lines.append(f"### {issue['issue_id']}：{issue['category']}")
            lines.append("")
            lines.append(f"- 出现次数：{issue['count']}")
            lines.append("- 代表工单：" + "、".join(issue["ticket_nos"][:8]))
            lines.append("- 代表标题：" + "；".join(issue["sample_titles"]))
            lines.append("")
    else:
        lines.append("未发现达到重复阈值的问题，或当前时间范围内没有工单。")
        lines.append("")

    lines.extend([f"## {next_section}. 相关制度依据", ""])
    next_section += 1

    evidence_by_issue: dict[str, list[dict[str, Any]]] = {}

    for item in evidence:
        evidence_by_issue.setdefault(str(item["issue_id"]), []).append(item)

    for issue in recurring_issues:
        issue_evidence = evidence_by_issue.get(issue["issue_id"], [])
        lines.append(f"### {issue['category']}")
        lines.append("")

        if issue_evidence:
            for item in issue_evidence:
                lines.append(
                    f"- 《{item['title']}》v{item['version']}："
                    f"{item['section_path']} "
                    f"（相似度 {float(item['similarity']):.4f}）"
                )
        else:
            lines.append("- 知识库未检索到匹配制度，需人工确认。")

        lines.append("")

    lines.extend(
        [
            f"## {next_section}. 风险与建议",
            "",
        ]
    )
    next_section += 1

    if recurring_issues:
        lines.append(
            "建议优先复核高频故障对应的处理规范，并检查是否存在共性配置、权限或容量问题。"
        )
    else:
        lines.append("当前没有足够的重复问题数据形成趋势建议。")

    lines.extend(
        [
            "",
            f"## {next_section}. 数据局限",
            "",
            "- 报告仅基于系统中的结构化模拟工单，未覆盖线下报障。",
            "- 故障分类基于确定性关键词规则，可能存在分类偏差。",
            "- 制度引用仅表示语义检索命中，不替代人工审核。",
            "",
            f"## {next_section + 1}. 参考来源",
            "",
        ]
    )

    sources = {
        (
            item["doc_id"],
            item["title"],
            item["version"],
            item["section_path"],
        )
        for item in evidence
    }

    if sources:
        for doc_id, title, version, section_path in sorted(sources):
            lines.append(f"- `{doc_id}`《{title}》v{version}：{section_path}")
    else:
        lines.append("- 无")

    return "\n".join(lines).strip() + "\n"
