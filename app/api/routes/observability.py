from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, status

from app.observability import get_trace_detail, list_traces
from app.schemas.observability import TraceDetail, TraceSummary

router = APIRouter(
    prefix="/api/observability",
    tags=["observability"],
)


@router.get("/traces", response_model=list[TraceSummary])
def list_traces_api(
    session_id: str | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
) -> list[TraceSummary]:
    return [
        TraceSummary.model_validate(item)
        for item in list_traces(session_id=session_id, limit=limit)
    ]


@router.get("/traces/{trace_id}", response_model=TraceDetail)
def get_trace_api(trace_id: str) -> TraceDetail:
    trace_detail = get_trace_detail(trace_id)
    if trace_detail is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Trace 不存在或已被内存缓冲区淘汰",
        )
    return TraceDetail.model_validate(trace_detail)
