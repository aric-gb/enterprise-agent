from __future__ import annotations

from typing import Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import (
    KNOWLEDGE_EMBEDDING_DIMENSIONS,
    KnowledgeChunk,
    KnowledgeDocument,
)
from app.retrieval.models import KnowledgeHit, RetrievalError


def search_dense(
    db: Session,
    query_vector: Sequence[float],
    *,
    top_k: int,
    minimum_similarity: float,
    allowed_access_levels: Sequence[str],
) -> list[KnowledgeHit]:
    if len(query_vector) != KNOWLEDGE_EMBEDDING_DIMENSIONS:
        raise RetrievalError(
            "查询向量必须为 "
            f"{KNOWLEDGE_EMBEDDING_DIMENSIONS} 维，当前为 {len(query_vector)}"
        )

    if not 1 <= top_k <= 100:
        raise RetrievalError("Dense 候选数必须在 1 到 100 之间")

    if not 0.0 <= minimum_similarity <= 1.0:
        raise RetrievalError("minimum_similarity 必须在 0 到 1 之间")

    allowed_levels = tuple(dict.fromkeys(allowed_access_levels))
    if not allowed_levels:
        return []

    distance = KnowledgeChunk.embedding.cosine_distance(query_vector)
    statement = (
        select(KnowledgeChunk, KnowledgeDocument, distance)
        .join(
            KnowledgeDocument,
            KnowledgeDocument.doc_id == KnowledgeChunk.doc_id,
        )
        .where(
            KnowledgeDocument.status == "active",
            KnowledgeDocument.access_level.in_(allowed_levels),
            distance <= (1.0 - minimum_similarity),
        )
        .order_by(distance, KnowledgeChunk.chunk_id)
        .limit(top_k)
    )

    rows = db.execute(statement).all()
    hits: list[KnowledgeHit] = []

    for chunk, document, raw_distance in rows:
        similarity = min(1.0, max(0.0, 1.0 - float(raw_distance)))

        hits.append(
            KnowledgeHit(
                chunk_id=chunk.chunk_id,
                doc_id=document.doc_id,
                title=document.title,
                version=document.version,
                section_path=chunk.section_path,
                content=chunk.content,
                access_level=document.access_level,
                similarity=similarity,
                dense_score=similarity,
                retrieval_sources=("dense",),
            )
        )

    return hits
