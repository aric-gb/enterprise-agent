import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.agent.graph import run_agent
from app.api.dependencies import (
    KnowledgeSearch,
    get_chat_llm_client,
    get_knowledge_search,
)
from app.db.session import get_db
from app.llm.client import LLMClient, LLMServiceError
from app.schemas.chat import (
    ChatRequest,
    ChatResponse,
    KnowledgeSource,
    ToolTraceItem,
)
from app.schemas.ticket import TicketInfo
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


@router.post("", response_model=ChatResponse)
def chat_api(
    payload: ChatRequest,
    db: Session = Depends(get_db),
    client: LLMClient = Depends(get_chat_llm_client),
    knowledge_search: KnowledgeSearch = Depends(get_knowledge_search),
) -> ChatResponse:
    try:
        session = get_or_create_session(
            db,
            payload.session_id,
        )
        history_selection = load_history(
            db,
            session,
        )

        agent_result = run_agent(
            client,
            db,
            payload.message,
            knowledge_retriever=knowledge_search,
            conversation_history=history_selection.messages,
            conversation_summary=history_selection.summary,
            actor_employee_id=payload.actor_employee_id,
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
            summary=history_selection.summary,
        )
        db.commit()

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

    ticket = extract_ticket_from_trace(agent_result.tool_trace)

    return ChatResponse(
        session_id=session.id,
        reply=agent_result.final_reply,
        ticket=ticket,
        tool_trace=[
            ToolTraceItem.model_validate(item) for item in agent_result.tool_trace
        ],
        sources=[
            KnowledgeSource.model_validate(item) for item in agent_result.knowledge_hits
        ],
        termination_reason=agent_result.termination_reason or None,
    )
