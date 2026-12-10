from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from typing import Protocol

from sqlalchemy.orm import Session

from app.llm.embedding_client import EmbeddingClient, get_embedding_client
from app.retrieval.bm25 import DatabaseBM25Retriever
from app.retrieval.dense import search_dense
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.models import (
    KnowledgeHit,
    RetrievalError,
    RetrievalMode,
    RetrievalOptions,
    RetrievalResult,
    RetrievalTimings,
)

logger = logging.getLogger(__name__)

DenseRetriever = Callable[..., list[KnowledgeHit]]


class _BM25Retriever(Protocol):
    def warm(
        self,
        db: Session,
        *,
        allowed_access_levels: Sequence[str],
    ) -> int: ...

    def retrieve(
        self,
        db: Session,
        query: str,
        *,
        top_k: int,
        allowed_access_levels: Sequence[str],
    ) -> list[KnowledgeHit]: ...


class _Reranker(Protocol):
    def rerank(
        self,
        query: str,
        hits: Sequence[KnowledgeHit],
        *,
        top_k: int,
    ) -> list[KnowledgeHit]: ...


class HybridRetrievalPipeline:
    def __init__(
        self,
        *,
        embedding_client: EmbeddingClient | None = None,
        dense_retriever: DenseRetriever = search_dense,
        bm25_retriever: _BM25Retriever | None = None,
        reranker: _Reranker | None = None,
        candidate_k: int = 20,
        rrf_k: int = 60,
        rerank_candidate_k: int = 10,
        minimum_rerank_score: float = 0.0,
        rerank_fail_open: bool = True,
    ) -> None:
        if not 1 <= candidate_k <= 100:
            raise RetrievalError("候选数必须在 1 到 100 之间")

        if not 1 <= rerank_candidate_k <= 100:
            raise RetrievalError("Reranker 候选数必须在 1 到 100 之间")

        if rrf_k < 1:
            raise RetrievalError("RRF k 必须大于等于 1")

        if not 0.0 <= minimum_rerank_score <= 1.0:
            raise RetrievalError("最小 Reranker 分数必须在 0 到 1 之间")

        self.embedding_client = embedding_client
        self.dense_retriever = dense_retriever
        self.bm25_retriever = bm25_retriever or DatabaseBM25Retriever()
        self.reranker = reranker
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k
        self.rerank_candidate_k = rerank_candidate_k
        self.minimum_rerank_score = minimum_rerank_score
        self.rerank_fail_open = rerank_fail_open

    def warm(
        self,
        db: Session,
        *,
        allowed_access_levels: Sequence[str],
    ) -> int:
        return self.bm25_retriever.warm(
            db,
            allowed_access_levels=allowed_access_levels,
        )

    def search(
        self,
        db: Session,
        query: str,
        *,
        options: RetrievalOptions,
        query_vector: Sequence[float] | None = None,
    ) -> RetrievalResult:
        started = time.perf_counter()
        timings = RetrievalTimings()
        allowed_levels = tuple(dict.fromkeys(options.allowed_access_levels))

        if not allowed_levels:
            timings.total_ms = _elapsed_ms(started)
            return RetrievalResult(
                hits=(),
                mode=options.mode,
                timings=timings,
                candidate_counts={"dense": 0, "bm25": 0, "fused": 0},
            )

        vector = query_vector
        dense_hits: list[KnowledgeHit] = []
        bm25_hits: list[KnowledgeHit] = []
        candidate_k = max(self.candidate_k, options.top_k)

        if options.mode in {
            RetrievalMode.DENSE,
            RetrievalMode.HYBRID,
            RetrievalMode.HYBRID_RERANK,
        }:
            if vector is None:
                embed_started = time.perf_counter()
                client = self.embedding_client or get_embedding_client()
                vector = client.embed_texts([query])[0]
                timings.embedding_ms = _elapsed_ms(embed_started)

        if options.mode == RetrievalMode.DENSE:
            dense_started = time.perf_counter()
            dense_hits = self.dense_retriever(
                db,
                vector,
                top_k=options.top_k,
                minimum_similarity=options.minimum_similarity,
                allowed_access_levels=allowed_levels,
            )
            timings.dense_ms = _elapsed_ms(dense_started)
            timings.total_ms = _elapsed_ms(started)
            return RetrievalResult(
                hits=tuple(dense_hits),
                mode=options.mode,
                timings=timings,
                candidate_counts={
                    "dense": len(dense_hits),
                    "bm25": 0,
                    "fused": len(dense_hits),
                },
            )

        if options.mode == RetrievalMode.BM25:
            bm25_started = time.perf_counter()
            bm25_hits = self.bm25_retriever.retrieve(
                db,
                query,
                top_k=options.top_k,
                allowed_access_levels=allowed_levels,
            )
            timings.bm25_ms = _elapsed_ms(bm25_started)
            timings.total_ms = _elapsed_ms(started)
            return RetrievalResult(
                hits=tuple(bm25_hits),
                mode=options.mode,
                timings=timings,
                candidate_counts={
                    "dense": 0,
                    "bm25": len(bm25_hits),
                    "fused": len(bm25_hits),
                },
            )

        dense_started = time.perf_counter()
        dense_hits = self.dense_retriever(
            db,
            vector,
            top_k=candidate_k,
            minimum_similarity=options.minimum_similarity,
            allowed_access_levels=allowed_levels,
        )
        timings.dense_ms = _elapsed_ms(dense_started)

        bm25_started = time.perf_counter()
        bm25_hits = self.bm25_retriever.retrieve(
            db,
            query,
            top_k=candidate_k,
            allowed_access_levels=allowed_levels,
        )
        timings.bm25_ms = _elapsed_ms(bm25_started)

        fusion_started = time.perf_counter()
        fusion_limit = (
            max(self.rerank_candidate_k, options.top_k)
            if options.mode == RetrievalMode.HYBRID_RERANK
            else options.top_k
        )
        fused_hits = reciprocal_rank_fusion(
            {
                "dense": dense_hits,
                "bm25": bm25_hits,
            },
            rrf_k=self.rrf_k,
            limit=fusion_limit,
        )
        timings.fusion_ms = _elapsed_ms(fusion_started)

        final_hits = fused_hits
        rerank_applied = False
        degraded = False
        error = ""

        if options.mode == RetrievalMode.HYBRID_RERANK and fused_hits:
            if self.reranker is None:
                raise RetrievalError(
                    "hybrid_rerank 模式未配置 Reranker"
                )

            rerank_started = time.perf_counter()
            try:
                final_hits = self.reranker.rerank(
                    query,
                    fused_hits,
                    top_k=options.top_k,
                )
                rerank_applied = True
            except Exception as exc:
                if not self.rerank_fail_open:
                    raise

                degraded = True
                error = str(exc)
                final_hits = fused_hits[: options.top_k]
                logger.warning(
                    "Reranker failed; falling back to RRF results: %s",
                    exc,
                )
            finally:
                timings.rerank_ms = _elapsed_ms(rerank_started)

            if rerank_applied:
                final_hits = [
                    hit
                    for hit in final_hits
                    if (hit.rerank_score or 0.0)
                    >= self.minimum_rerank_score
                ][: options.top_k]

        timings.total_ms = _elapsed_ms(started)
        return RetrievalResult(
            hits=tuple(final_hits),
            mode=options.mode,
            timings=timings,
            candidate_counts={
                "dense": len(dense_hits),
                "bm25": len(bm25_hits),
                "fused": len(fused_hits),
            },
            rerank_applied=rerank_applied,
            degraded=degraded,
            error=error,
        )


def _elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1_000.0
