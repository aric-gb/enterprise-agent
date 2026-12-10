from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

from app.retrieval.models import KnowledgeHit


def reciprocal_rank_fusion(
    ranked_lists: Mapping[str, Sequence[KnowledgeHit]],
    *,
    rrf_k: int = 60,
    limit: int = 20,
) -> list[KnowledgeHit]:
    """按 chunk_id 去重，并使用 RRF 融合多路排名。"""

    if rrf_k < 1:
        raise ValueError("rrf_k 必须大于等于 1")

    if limit < 1:
        raise ValueError("limit 必须大于等于 1")

    scores: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    hits_by_id: dict[str, KnowledgeHit] = {}
    sources: dict[str, list[str]] = {}

    for source_name, hits in ranked_lists.items():
        seen_in_source: set[str] = set()

        for rank, hit in enumerate(hits, start=1):
            if hit.chunk_id in seen_in_source:
                continue

            seen_in_source.add(hit.chunk_id)
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + (
                1.0 / (rrf_k + rank)
            )
            best_rank[hit.chunk_id] = min(
                rank,
                best_rank.get(hit.chunk_id, rank),
            )

            existing = hits_by_id.get(hit.chunk_id)
            if existing is None:
                hits_by_id[hit.chunk_id] = replace(
                    hit,
                    dense_score=(
                        hit.dense_score
                        if hit.dense_score is not None
                        else (
                            hit.similarity
                            if source_name == "dense"
                            else None
                        )
                    ),
                    bm25_score=(
                        hit.bm25_score
                        if hit.bm25_score is not None
                        else (
                            hit.similarity
                            if source_name == "bm25"
                            else None
                        )
                    ),
                )
            else:
                source_dense_score = (
                    hit.dense_score
                    if hit.dense_score is not None
                    else (
                        hit.similarity if source_name == "dense" else None
                    )
                )
                source_bm25_score = (
                    hit.bm25_score
                    if hit.bm25_score is not None
                    else (
                        hit.similarity if source_name == "bm25" else None
                    )
                )
                hits_by_id[hit.chunk_id] = replace(
                    existing,
                    dense_score=(
                        existing.dense_score
                        if existing.dense_score is not None
                        else source_dense_score
                    ),
                    bm25_score=(
                        existing.bm25_score
                        if existing.bm25_score is not None
                        else source_bm25_score
                    ),
                )

            source_list = sources.setdefault(hit.chunk_id, [])
            if source_name not in source_list:
                source_list.append(source_name)

    if not scores:
        return []

    max_score = max(scores.values())
    ordered_ids = sorted(
        scores,
        key=lambda chunk_id: (
            -scores[chunk_id],
            best_rank[chunk_id],
            chunk_id,
        ),
    )[:limit]

    fused: list[KnowledgeHit] = []
    for chunk_id in ordered_ids:
        base = hits_by_id[chunk_id]
        fused.append(
            replace(
                base,
                similarity=min(1.0, scores[chunk_id] / max_score),
                rrf_score=scores[chunk_id],
                retrieval_sources=tuple(sources[chunk_id]),
            )
        )

    return fused
