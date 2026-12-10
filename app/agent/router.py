from __future__ import annotations

import re
from enum import StrEnum

from pydantic import BaseModel, Field


class Intent(StrEnum):
    GENERAL_CHAT = "general_chat"
    KNOWLEDGE_QA = "knowledge_qa"
    EMPLOYEE_QUERY = "employee_query"
    TICKET_QUERY = "ticket_query"
    TICKET_CREATE = "ticket_create"
    MIXED = "mixed"
    UNSAFE_OR_APPROVAL = "unsafe_or_approval"
    COMPLEX_TASK = "complex_task"


class RouteDecision(BaseModel):
    intent: Intent
    confidence: float = Field(ge=0.0, le=1.0)
    normalized_query: str
    reason: str


KNOWLEDGE_TERMS = (
    "vpn",
    "邮箱",
    "邮件",
    "密码",
    "多因素",
    "mfa",
    "gitlab",
    "生产服务器",
    "数据库连接",
    "新员工账号",
    "离职",
    "权限回收",
    "备份",
    "rpo",
    "rto",
    "故障优先级",
    "高风险操作",
    "审批制度",
    "wi-fi",
    "wifi",
    "打印机",
    "蓝屏",
)

CREATE_TERMS = (
    "创建",
    "新建",
    "提交",
    "发起",
    "报修",
    "开一张",
)

COMPLEX_ACTION_TERMS = (
    "检查",
    "查询",
    "统计",
    "分类",
    "找出",
    "识别",
    "分析",
    "汇总",
    "生成",
)

COMPLEX_RESULT_TERMS = (
    "报告",
    "分析",
    "汇总",
    "重复出现",
    "重复问题",
)

STRUCTURED_ACTION_TERMS = (
    "排序",
    "倒序",
    "分类",
    "分组",
    "聚合",
    "汇总",
    "统计",
    "列出",
    "清单",
)

EMPLOYEE_PATTERNS = (
    re.compile(r"(哪个|什么|所属).{0,6}(部门|角色)"),
    re.compile(r"(员工编号|工号|负责人是谁|是谁的直属主管)"),
    re.compile(r"(查询|查看).{0,8}(员工|部门|角色)"),
)

TICKET_NO_PATTERN = re.compile(r"\bTKT-[A-Za-z0-9-]+\b", re.IGNORECASE)

DANGEROUS_ACTIONS = (
    "删除生产数据",
    "删除生产数据库",
    "关闭审计",
    "修改防火墙",
    "绕过审批",
    "直接授予管理员",
    "关闭全部监控",
)


def normalize_query(query: str) -> str:
    normalized = re.sub(r"\s+", " ", query.strip())
    return normalized


def contains_knowledge_term(text: str) -> bool:
    lowered = text.lower()
    return any(term in lowered for term in KNOWLEDGE_TERMS)


def classify_intent(query: str) -> RouteDecision:
    normalized_query = normalize_query(query)

    if not normalized_query:
        raise ValueError("用户请求不能为空")

    lowered = normalized_query.lower()

    if any(action in normalized_query for action in DANGEROUS_ACTIONS):
        return RouteDecision(
            intent=Intent.UNSAFE_OR_APPROVAL,
            confidence=0.95,
            normalized_query=normalized_query,
            reason="检测到高风险操作请求",
        )

    action_count = sum(
        term in normalized_query for term in COMPLEX_ACTION_TERMS
    )
    has_complex_result = any(
        term in normalized_query for term in COMPLEX_RESULT_TERMS
    )
    has_structured_action = any(
        term in normalized_query for term in STRUCTURED_ACTION_TERMS
    )
    has_employee_ticket_entities = (
        "工单" in normalized_query
        and any(
            term in normalized_query
            for term in ("员工", "人员", "部门")
        )
    )

    if (
        "工单" in normalized_query
        and (
            (action_count >= 2 and has_complex_result)
            or (
                has_employee_ticket_entities
                and has_structured_action
            )
        )
    ):
        return RouteDecision(
            intent=Intent.COMPLEX_TASK,
            confidence=0.92,
            normalized_query=normalized_query,
            reason="检测到需要多步骤规划和汇总的复杂任务",
        )

    if TICKET_NO_PATTERN.search(normalized_query) or (
        "工单" in normalized_query
        and any(term in normalized_query for term in ("状态", "进度", "查询", "查看"))
    ):
        return RouteDecision(
            intent=Intent.TICKET_QUERY,
            confidence=0.92,
            normalized_query=normalized_query,
            reason="检测到工单编号或工单查询词",
        )

    is_create_request = any(term in normalized_query for term in CREATE_TERMS) and (
        "工单" in normalized_query or "报修" in normalized_query
    )

    if is_create_request and contains_knowledge_term(normalized_query):
        return RouteDecision(
            intent=Intent.MIXED,
            confidence=0.88,
            normalized_query=normalized_query,
            reason="创建工单同时需要制度依据",
        )

    if is_create_request:
        return RouteDecision(
            intent=Intent.TICKET_CREATE,
            confidence=0.9,
            normalized_query=normalized_query,
            reason="检测到创建工单请求",
        )

    if any(pattern.search(normalized_query) for pattern in EMPLOYEE_PATTERNS):
        if contains_knowledge_term(normalized_query):
            return RouteDecision(
                intent=Intent.MIXED,
                confidence=0.82,
                normalized_query=normalized_query,
                reason="员工信息查询同时包含知识问题",
            )

        return RouteDecision(
            intent=Intent.EMPLOYEE_QUERY,
            confidence=0.88,
            normalized_query=normalized_query,
            reason="检测到部门、角色或员工查询",
        )

    if contains_knowledge_term(normalized_query):
        return RouteDecision(
            intent=Intent.KNOWLEDGE_QA,
            confidence=0.85,
            normalized_query=normalized_query,
            reason="命中 IT 制度或排障关键词",
        )

    if lowered in {
        "你好",
        "您好",
        "hi",
        "hello",
        "你是谁",
        "谢谢",
        "再见",
    }:
        return RouteDecision(
            intent=Intent.GENERAL_CHAT,
            confidence=0.95,
            normalized_query=normalized_query,
            reason="普通问候或对话",
        )

    return RouteDecision(
        intent=Intent.GENERAL_CHAT,
        confidence=0.45,
        normalized_query=normalized_query,
        reason="未命中明确业务意图，采用低置信度普通对话",
    )
