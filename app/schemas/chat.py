from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.ticket import TicketInfo


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    session_id: UUID | None = None
    actor_employee_id: int | None = Field(default=None, ge=1)
    message: str = Field(min_length=1, max_length=5000)


class ToolTraceItem(BaseModel):
    tool_name: str
    arguments: Any
    result: dict[str, Any]


class KnowledgeSource(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    version: str
    section_path: str
    similarity: float = Field(ge=0.0, le=1.0)


class ChatResponse(BaseModel):
    session_id: UUID
    reply: str
    ticket: TicketInfo | None = None
    tool_trace: list[ToolTraceItem] = Field(default_factory=list)
    sources: list[KnowledgeSource] = Field(default_factory=list)
    termination_reason: str | None = None
