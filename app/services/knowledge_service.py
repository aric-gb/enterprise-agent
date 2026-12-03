from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import KnowledgeChunk, KnowledgeDocument
from app.llm.embedding_client import get_embedding_client


@dataclass(frozen=True)
class KnowledgeHit:
    chunk_id: str
    doc_id: str
    title: str
    version: str
    section_path: str
    content: str
    access_level: str
    similarity: float


class KnowledgeSearchError(RuntimeError):
    """知识检索输入或执行失败。"""


def search_knowledge(
    db: Session,
    query: str,
    *,
    top_k: int = 5,
    minimum_similarity: float = 0.0,
    allowed_access_levels: Sequence[str] = ("internal",),
) -> list[KnowledgeHit]:
    normalized_query = query.strip()

    if not normalized_query:
        raise KnowledgeSearchError("知识检索问题不能为空")

    if not 1 <= top_k <= 20:
        raise KnowledgeSearchError("top_k 必须在 1 到 20 之间")

    if not 0.0 <= minimum_similarity <= 1.0:
        raise KnowledgeSearchError("minimum_similarity 必须在 0 到 1 之间")

    allowed_levels = tuple(dict.fromkeys(allowed_access_levels))

    if not allowed_levels:
        return []

    query_vector = get_embedding_client().embed_texts(
        [normalized_query]
    )[0]

    return search_knowledge_by_vector(
        db,
        query_vector,
        top_k=top_k,
        minimum_similarity=minimum_similarity,
        allowed_access_levels=allowed_levels,
    )


def search_knowledge_by_vector(
    db: Session,
    query_vector: Sequence[float],
    *,
    top_k: int = 5,
    minimum_similarity: float = 0.0,
    allowed_access_levels: Sequence[str] = ("internal",),
) -> list[KnowledgeHit]:
    if len(query_vector) != 1024:
        raise KnowledgeSearchError(
            f"查询向量必须为 1024 维，当前为 {len(query_vector)}"
        )

    if not 1 <= top_k <= 20:
        raise KnowledgeSearchError("top_k 必须在 1 到 20 之间")

    if not 0.0 <= minimum_similarity <= 1.0:
        raise KnowledgeSearchError("minimum_similarity 必须在 0 到 1 之间")

    allowed_levels = tuple(dict.fromkeys(allowed_access_levels))

    if not allowed_levels:
        return []

    distance = KnowledgeChunk.embedding.cosine_distance(
        query_vector
    )

    statement = (
        select(KnowledgeChunk, KnowledgeDocument, distance)
        .join(
            KnowledgeDocument,
            KnowledgeDocument.doc_id == KnowledgeChunk.doc_id,
        )
        .where(
            KnowledgeDocument.status == "active",
            KnowledgeDocument.access_level.in_(allowed_levels),
        )
        .order_by(distance)
        .limit(top_k)
    )

    rows = db.execute(statement).all()
    hits: list[KnowledgeHit] = []

    for chunk, document, raw_distance in rows:
        similarity = 1.0 - float(raw_distance)

        if similarity < minimum_similarity:
            continue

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
            )
        )

    return hits

