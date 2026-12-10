from __future__ import annotations

from functools import lru_cache
from typing import Sequence

from sqlalchemy.orm import Session

from app.config import get_settings
from app.observability import agent_span, mark_span_status
from app.retrieval import (
    HybridRetrievalPipeline,
    KnowledgeHit,
    RetrievalError,
    RetrievalMode,
    RetrievalOptions,
    RetrievalResult,
    RetrievalTimings,
    coerce_retrieval_mode,
)
from app.retrieval.bm25 import DatabaseBM25Retriever
from app.retrieval.dense import search_dense
from app.retrieval.reranker import DashScopeReranker


class KnowledgeSearchError(RetrievalError):
    """知识检索输入或执行失败。"""


@lru_cache
def get_retrieval_pipeline() -> HybridRetrievalPipeline:
    settings = get_settings()
    rerank_key = (
        settings.rag_reranker_api_key.get_secret_value().strip()
        or settings.embedding_api_key.get_secret_value().strip()
        or settings.dashscope_api_key.get_secret_value().strip()
    )
    reranker = None
    if rerank_key:
        reranker = DashScopeReranker(
            api_key=rerank_key,
            endpoint=settings.rag_reranker_endpoint,
            model=settings.rag_reranker_model,
            timeout_seconds=settings.rag_reranker_timeout_seconds,
            max_retries=settings.rag_reranker_max_retries,
        )

    return HybridRetrievalPipeline(
        bm25_retriever=DatabaseBM25Retriever(
            title_weight=settings.rag_bm25_title_weight,
            cache_size=settings.rag_bm25_cache_size,
        ),
        reranker=reranker,
        candidate_k=settings.rag_candidate_k,
        rrf_k=settings.rag_rrf_k,
        rerank_candidate_k=settings.rag_rerank_candidate_k,
        minimum_rerank_score=settings.rag_min_reranker_score,
        rerank_fail_open=settings.rag_rerank_fail_open,
    )


def search_knowledge_with_trace(
    db: Session,
    query: str,
    *,
    top_k: int = 5,
    minimum_similarity: float = 0.0,
    allowed_access_levels: Sequence[str] = ("internal",),
    retrieval_mode: RetrievalMode | str | None = None,
    query_vector: Sequence[float] | None = None,
    pipeline: HybridRetrievalPipeline | None = None,
) -> RetrievalResult:
    normalized_query = query.strip()

    if not normalized_query:
        raise KnowledgeSearchError("知识检索问题不能为空")

    if not 1 <= top_k <= 20:
        raise KnowledgeSearchError("top_k 必须在 1 到 20 之间")

    if not 0.0 <= minimum_similarity <= 1.0:
        raise KnowledgeSearchError("minimum_similarity 必须在 0 到 1 之间")

    resolved_mode = coerce_retrieval_mode(
        retrieval_mode or get_settings().rag_retrieval_mode
    )
    allowed_levels = tuple(dict.fromkeys(allowed_access_levels))

    if not allowed_levels:
        return RetrievalResult(
            hits=(),
            mode=resolved_mode,
            timings=RetrievalTimings(),
            candidate_counts={"dense": 0, "bm25": 0, "fused": 0},
        )

    options = RetrievalOptions(
        mode=resolved_mode,
        top_k=top_k,
        minimum_similarity=minimum_similarity,
        allowed_access_levels=allowed_levels,
    )

    return (pipeline or get_retrieval_pipeline()).search(
        db,
        normalized_query,
        options=options,
        query_vector=query_vector,
    )


def search_knowledge(
    db: Session,
    query: str,
    *,
    top_k: int = 5,
    minimum_similarity: float = 0.0,
    allowed_access_levels: Sequence[str] = ("internal",),
    retrieval_mode: RetrievalMode | str | None = None,
) -> list[KnowledgeHit]:
    with agent_span(
        "rag.search",
        node_name="retriever",
        tool_name="search_knowledge",
        input_data={
            "query": query,
            "top_k": top_k,
            "minimum_similarity": minimum_similarity,
            "allowed_access_levels": list(allowed_access_levels),
            "retrieval_mode": str(
                retrieval_mode or get_settings().rag_retrieval_mode
            ),
        },
        attributes={
            "db.system": "postgresql",
            "db.operation.name": "hybrid_retrieval",
        },
    ) as span:
        result = search_knowledge_with_trace(
            db,
            query,
            top_k=top_k,
            minimum_similarity=minimum_similarity,
            allowed_access_levels=allowed_access_levels,
            retrieval_mode=retrieval_mode,
        )
        hits = list(result.hits)
        mark_span_status(
            span,
            success=True,
            output={
                "hit_count": len(hits),
                "empty_result": not hits,
                "retrieval_mode": result.mode.value,
                "rerank_applied": result.rerank_applied,
                "degraded": result.degraded,
                "candidate_counts": dict(result.candidate_counts),
                "timings_ms": result.timings.as_dict(),
                "hits": [
                    {
                        "chunk_id": hit.chunk_id,
                        "doc_id": hit.doc_id,
                        "section_path": hit.section_path,
                        "similarity": hit.similarity,
                    }
                    for hit in hits
                ],
            },
        )
        span.set_attribute("rag.hit_count", len(hits))
        span.set_attribute("rag.retrieval_mode", result.mode.value)
        span.set_attribute("rag.rerank_applied", result.rerank_applied)
        span.set_attribute("rag.degraded", result.degraded)
        span.set_attribute(
            "rag.total_latency_ms",
            round(result.timings.total_ms, 3),
        )
        return hits


def search_knowledge_by_vector(
    db: Session,
    query_vector: Sequence[float],
    *,
    top_k: int = 5,
    minimum_similarity: float = 0.0,
    allowed_access_levels: Sequence[str] = ("internal",),
) -> list[KnowledgeHit]:
    if not 1 <= top_k <= 20:
        raise KnowledgeSearchError("top_k 必须在 1 到 20 之间")

    if not 0.0 <= minimum_similarity <= 1.0:
        raise KnowledgeSearchError("minimum_similarity 必须在 0 到 1 之间")

    allowed_levels = tuple(dict.fromkeys(allowed_access_levels))

    if not allowed_levels:
        return []

    try:
        return search_dense(
            db,
            query_vector,
            top_k=top_k,
            minimum_similarity=minimum_similarity,
            allowed_access_levels=allowed_levels,
        )
    except RetrievalError as exc:
        raise KnowledgeSearchError(str(exc)) from exc

