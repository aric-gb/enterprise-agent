import json
import logging
import threading
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from queue import Empty
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from opentelemetry.trace import SpanKind
from sqlalchemy.orm import Session

from app.agent.graph import run_agent
from app.api.dependencies import (
    KnowledgeSearch,
    get_chat_llm_client,
    get_knowledge_search,
)
from app.db.session import SessionLocal, get_db
from app.llm.client import LLMClient, LLMServiceError
from app.observability import (
    agent_span,
    get_current_trace_id,
    get_trace_detail,
    live_trace_context,
    mark_span_status,
    subscribe_live_trace,
    unsubscribe_live_trace,
)
from app.schemas.chat import (
    ChatRequest,
    ChatResponse,
    KnowledgeSource,
    ToolTraceItem,
)
from app.schemas.ticket import TicketInfo
from app.security import (
    Principal,
    enforce_chat_rate_limit,
    get_current_principal,
    resolve_actor_employee_id,
)
from app.services.conversation_service import (
    ConversationSessionNotFound,
    append_turn,
    get_or_create_session,
    load_history,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/chat",
    tags=["chat"],
)


def extract_ticket_from_trace(
    tool_trace: list[dict[str, Any]],
) -> TicketInfo | None:
    for trace_item in reversed(tool_trace):
        if trace_item["tool_name"] not in {
            "create_ticket",
            "get_ticket",
        }:
            continue

        result = trace_item.get("result", {})

        if not result.get("success"):
            continue

        ticket_data = result.get("ticket")

        if ticket_data:
            return TicketInfo.model_validate(ticket_data)

    return None


def _execute_chat(
    payload: ChatRequest,
    db: Session,
    client: LLMClient,
    knowledge_search: KnowledgeSearch,
    actor_employee_id: int | None,
) -> ChatResponse:
    session = get_or_create_session(
        db,
        payload.session_id,
    )
    history_selection = load_history(
        db,
        session,
        current_message=payload.message,
        summary_client=client,
    )

    agent_result = run_agent(
        client,
        db,
        payload.message,
        knowledge_retriever=knowledge_search,
        conversation_history=history_selection.messages,
        conversation_summary=history_selection.summary,
        actor_employee_id=actor_employee_id,
        session_id=session.id,
    )
    sources = [
        KnowledgeSource.model_validate(item).model_dump()
        for item in agent_result.knowledge_hits
    ]

    append_turn(
        db,
        session=session,
        user_message=payload.message,
        assistant_message=agent_result.final_reply,
        sources=sources,
        tool_trace=agent_result.tool_trace,
        summary=(
            history_selection.summary
            if history_selection.summary_updated
            else None
        ),
    )
    db.commit()

    ticket = extract_ticket_from_trace(agent_result.tool_trace)

    return ChatResponse(
        session_id=session.id,
        trace_id=agent_result.trace_id,
        reply=agent_result.final_reply,
        ticket=ticket,
        tool_trace=[
            ToolTraceItem.model_validate(item)
            for item in agent_result.tool_trace
        ],
        sources=[
            KnowledgeSource.model_validate(item)
            for item in agent_result.knowledge_hits
        ],
        termination_reason=agent_result.termination_reason or None,
        task_id=agent_result.task_id,
        task_status=agent_result.task_status,
        task_plan=agent_result.task_plan,
        report_markdown=agent_result.report_markdown,
        task_verification=agent_result.task_verification,
    )


@router.post("", response_model=ChatResponse)
def chat_api(
    payload: ChatRequest,
    db: Session = Depends(get_db),
    principal: Principal | None = Depends(get_current_principal),
    _: None = Depends(enforce_chat_rate_limit),
    client: LLMClient = Depends(get_chat_llm_client),
    knowledge_search: KnowledgeSearch = Depends(get_knowledge_search),
) -> ChatResponse:
    actor_employee_id = resolve_actor_employee_id(
        payload.actor_employee_id,
        principal,
    )
    try:
        return _execute_chat(
            payload,
            db,
            client,
            knowledge_search,
            actor_employee_id,
        )

    except ConversationSessionNotFound as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except LLMServiceError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        db.rollback()
        logger.exception("Agent execution failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Agent 执行失败",
        ) from exc


def _execute_stream_chat(
    payload: ChatRequest,
    client: LLMClient,
    knowledge_search: KnowledgeSearch,
    actor_employee_id: int | None,
) -> ChatResponse:
    with SessionLocal() as db:
        try:
            return _execute_chat(
                payload,
                db,
                client,
                knowledge_search,
                actor_employee_id,
            )
        except Exception:
            db.rollback()
            raise


def _json_line(event: dict[str, Any]) -> str:
    return json.dumps(event, ensure_ascii=False) + "\n"


@router.post("/stream")
def chat_stream_api(
    payload: ChatRequest,
    stream_id: UUID = Query(),
    principal: Principal | None = Depends(get_current_principal),
    _: None = Depends(enforce_chat_rate_limit),
    client: LLMClient = Depends(get_chat_llm_client),
    knowledge_search: KnowledgeSearch = Depends(get_knowledge_search),
) -> StreamingResponse:
    actor_employee_id = resolve_actor_employee_id(
        payload.actor_employee_id,
        principal,
    )
    run_id = str(stream_id)
    stream_started_monotonic = time.perf_counter()

    def event_stream() -> Iterator[str]:
        subscriber = subscribe_live_trace(run_id)

        def run_worker() -> None:
            started_monotonic = time.perf_counter()
            started_at = datetime.now(UTC).isoformat()
            try:
                with agent_span(
                    "POST /api/chat",
                    node_name="agent",
                    kind=SpanKind.SERVER,
                    input_data={
                        "message": payload.message,
                        "actor_employee_id": actor_employee_id,
                    },
                    publish_live=False,
                ) as root_span:
                    trace_id = get_current_trace_id()
                    root_context = root_span.get_span_context()
                    subscriber.put(
                        {
                            "type": "trace_started",
                            "trace": {
                                "trace_id": trace_id,
                                "span_id": format(
                                    root_context.span_id,
                                    "016x",
                                ),
                                "parent_span_id": "",
                                "name": "POST /api/chat",
                                "type": "HTTP",
                                "status": "running",
                                "start_time": started_at,
                                "latency_ms": None,
                                "token_usage": None,
                            },
                        }
                    )

                    try:
                        with live_trace_context(run_id):
                            response = _execute_stream_chat(
                                payload,
                                client,
                                knowledge_search,
                                actor_employee_id,
                            )
                    except ConversationSessionNotFound as exc:
                        mark_span_status(
                            root_span,
                            success=False,
                            error=str(exc),
                            error_type="ConversationSessionNotFound",
                        )
                        subscriber.put(
                            {
                                "type": "failed",
                                "status_code": (
                                    status.HTTP_404_NOT_FOUND
                                ),
                                "error": str(exc),
                            }
                        )
                        return
                    except LLMServiceError as exc:
                        mark_span_status(
                            root_span,
                            success=False,
                            error=str(exc),
                            error_type="LLMServiceError",
                        )
                        subscriber.put(
                            {
                                "type": "failed",
                                "status_code": (
                                    status.HTTP_502_BAD_GATEWAY
                                ),
                                "error": str(exc),
                            }
                        )
                        return
                    except Exception as exc:
                        logger.exception(
                            "Streaming agent execution failed"
                        )
                        mark_span_status(
                            root_span,
                            success=False,
                            error="Agent 执行失败",
                            error_type=type(exc).__name__,
                        )
                        subscriber.put(
                            {
                                "type": "failed",
                                "status_code": (
                                    status.HTTP_500_INTERNAL_SERVER_ERROR
                                ),
                                "error": "Agent 执行失败",
                            }
                        )
                        return

                    trace_detail = get_trace_detail(trace_id) or {}
                    latency_ms = round(
                        (time.perf_counter() - started_monotonic) * 1_000,
                        3,
                    )
                    trace_event = {
                        "trace_id": trace_id,
                        "span_id": format(root_context.span_id, "016x"),
                        "parent_span_id": "",
                        "name": "POST /api/chat",
                        "type": "HTTP",
                        "status": (
                            "failed"
                            if response.termination_reason
                            else "success"
                        ),
                        "start_time": started_at,
                        "latency_ms": latency_ms,
                        "token_usage": {
                            "total": int(
                                trace_detail.get("total_tokens", 0)
                            )
                        },
                    }
                    mark_span_status(
                        root_span,
                        success=not bool(
                            response.termination_reason
                        ),
                        output={
                            "trace_id": trace_id,
                            "session_id": str(response.session_id),
                            "termination_reason": (
                                response.termination_reason
                            ),
                        },
                        error=response.termination_reason,
                        error_type=(
                            "TerminationReason"
                            if response.termination_reason
                            else None
                        ),
                    )
                    subscriber.put(
                        {
                            "type": "completed",
                            "trace": trace_event,
                            "response": response.model_dump(mode="json"),
                        }
                    )
            finally:
                subscriber.put({"type": "_worker_done"})

        worker = threading.Thread(
            target=run_worker,
            name=f"agent-stream-{run_id[:8]}",
            daemon=True,
        )
        worker.start()

        try:
            trace_started = False
            while True:
                try:
                    event = subscriber.get(timeout=0.4)
                except Empty:
                    if trace_started:
                        yield _json_line(
                            {
                                "type": "heartbeat",
                                "latency_ms": round(
                                    (
                                        time.perf_counter()
                                        - stream_started_monotonic
                                    )
                                    * 1_000,
                                    3,
                                ),
                            }
                        )
                    continue

                if event.get("type") == "trace_started":
                    trace_started = True
                if event.get("type") == "_worker_done":
                    break
                yield _json_line(event)
        finally:
            worker.join(timeout=5)
            unsubscribe_live_trace(run_id, subscriber)

    return StreamingResponse(
        event_stream(),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
