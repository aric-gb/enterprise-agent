from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class AgentState(TypedDict):
    messages: Annotated[list[dict[str, Any]], operator.add]
    tool_trace: Annotated[list[dict[str, Any]], operator.add]

    # knowledge_context 是发给模型的格式化证据。
    # knowledge_hits 是保留给 API 和前端展示的来源列表。
    knowledge_context: str
    knowledge_hits: list[dict[str, Any]]

    # 路由分类结果
    intent: str
    normalized_query: str
    route_confidence: float
    route_reason: str

    # 执行预算和终止原因
    llm_rounds: int
    tool_rounds: int
    tool_call_counts: dict[str, int]
    termination_reason: str
