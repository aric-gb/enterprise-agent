from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class TokenUsage(BaseModel):
    input: int = 0
    output: int = 0
    total: int = 0


class TraceSpan(BaseModel):
    trace_id: str
    span_id: str
    parent_span_id: str = ""
    session_id: str = ""
    node_name: str = ""
    tool_name: str = ""
    name: str
    input: str = ""
    output: str = ""
    latency_ms: float = 0.0
    token_usage: TokenUsage | None = None
    status: str
    error: str = ""
    start_time: str | None = None
    end_time: str | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)


class TraceDetail(BaseModel):
    trace_id: str
    session_id: str = ""
    status: str
    root_name: str
    start_time: str | None = None
    end_time: str | None = None
    latency_ms: float = 0.0
    total_tokens: int = 0
    spans: list[TraceSpan]


class TraceSummary(BaseModel):
    trace_id: str
    session_id: str = ""
    status: str
    root_name: str
    start_time: str | None = None
    end_time: str | None = None
    latency_ms: float = 0.0
    total_tokens: int = 0
    span_count: int
