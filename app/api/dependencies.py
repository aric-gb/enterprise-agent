from collections.abc import Callable

from fastapi import HTTPException, status

from app.llm.client import (
    LLMClient,
    LLMConfigurationError,
    get_llm_client,
)
from app.services.knowledge_service import KnowledgeHit, search_knowledge

KnowledgeSearch = Callable[..., list[KnowledgeHit]]


def get_chat_llm_client() -> LLMClient:
    try:
        return get_llm_client()
    except LLMConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


def get_knowledge_search() -> KnowledgeSearch:
    return search_knowledge
