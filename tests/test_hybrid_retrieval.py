from __future__ import annotations

from dataclasses import replace

import pytest
from rank_bm25 import BM25L

from app.retrieval.bm25 import (
    DatabaseBM25Retriever,
    _BM25Entry,
    _BM25Snapshot,
)
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.models import (
    KnowledgeHit,
    RetrievalError,
    RetrievalMode,
    RetrievalOptions,
    coerce_retrieval_mode,
)
from app.retrieval.pipeline import HybridRetrievalPipeline
from app.retrieval.reranker import DashScopeReranker, RerankerError
from app.retrieval.tokenization import tokenize_text


def make_hit(
    chunk_id: str,
    *,
    doc_id: str | None = None,
    score: float = 0.8,
) -> KnowledgeHit:
    return KnowledgeHit(
        chunk_id=chunk_id,
        doc_id=doc_id or f"doc-{chunk_id}",
        title=f"title-{chunk_id}",
        version="1.0",
        section_path=f"section-{chunk_id}",
        content=f"content-{chunk_id}",
        access_level="internal",
        similarity=score,
    )


def make_options(
    mode: RetrievalMode,
    *,
    top_k: int = 3,
    access_levels: tuple[str, ...] = ("internal",),
) -> RetrievalOptions:
    return RetrievalOptions(
        mode=mode,
        top_k=top_k,
        minimum_similarity=0.0,
        allowed_access_levels=access_levels,
    )


def test_rrf_deduplicates_and_uses_both_rankings() -> None:
    dense = [make_hit("a"), make_hit("b"), make_hit("c")]
    bm25 = [make_hit("d"), make_hit("b"), make_hit("a")]

    fused = reciprocal_rank_fusion(
        {"dense": dense, "bm25": bm25},
        rrf_k=60,
        limit=4,
    )

    assert [hit.chunk_id for hit in fused] == ["a", "b", "d", "c"]
    hit_a = fused[0]
    assert hit_a.retrieval_sources == ("dense", "bm25")
    assert hit_a.dense_score == 0.8
    assert hit_a.bm25_score == 0.8
    assert hit_a.similarity == 1.0


def test_rrf_handles_duplicates_empty_and_invalid_parameters() -> None:
    duplicate = [make_hit("a"), make_hit("a"), make_hit("b")]
    fused = reciprocal_rank_fusion({"dense": duplicate}, limit=2)

    assert [hit.chunk_id for hit in fused] == ["a", "b"]
    assert reciprocal_rank_fusion({"dense": []}, limit=3) == []

    with pytest.raises(ValueError):
        reciprocal_rank_fusion({"dense": duplicate}, rrf_k=0, limit=3)

    with pytest.raises(ValueError):
        reciprocal_rank_fusion({"dense": duplicate}, limit=0)


def test_chinese_tokenizer_is_shared_for_index_and_query() -> None:
    tokens = tokenize_text("VPN 动态验证码失败，检查 GitLab_token")

    assert "vpn" in tokens
    assert "动态" in tokens
    assert "验证码" in tokens
    assert "gitlab_token" in tokens


def test_database_bm25_rank_and_empty_query(monkeypatch) -> None:
    entries = (
        _BM25Entry(
            chunk_id="vpn",
            doc_id="doc-vpn",
            title="VPN 故障",
            version="1.0",
            section_path="认证",
            content="动态验证码失败时重新绑定认证设备",
            access_level="internal",
        ),
        _BM25Entry(
            chunk_id="mail",
            doc_id="doc-mail",
            title="邮箱容量",
            version="1.0",
            section_path="清理",
            content="企业邮箱容量已满无法收信",
            access_level="internal",
        ),
    )
    corpus = [
        tokenize_text(entry.title)
        + tokenize_text(entry.section_path)
        + tokenize_text(entry.content)
        for entry in entries
    ]
    snapshot = _BM25Snapshot(
        fingerprint="test",
        entries=entries,
        index=BM25L(corpus),
    )
    retriever = DatabaseBM25Retriever()
    monkeypatch.setattr(
        retriever,
        "_get_snapshot",
        lambda *args, **kwargs: snapshot,
    )

    hits = retriever.retrieve(
        object(),
        "动态验证码失败",
        top_k=2,
        allowed_access_levels=("internal",),
    )
    empty_hits = retriever.retrieve(
        object(),
        "？！",
        top_k=2,
        allowed_access_levels=("internal",),
    )

    assert hits[0].chunk_id == "vpn"
    assert hits[0].bm25_score is not None
    assert hits[0].bm25_score > 0
    assert empty_hits == []


def test_dashscope_reranker_orders_and_validates_results(monkeypatch) -> None:
    reranker = DashScopeReranker(
        api_key="test-key",
        endpoint="https://example.invalid/rerank",
        model="gte-rerank-v2",
    )
    hits = [make_hit("a"), make_hit("b")]
    monkeypatch.setattr(
        reranker,
        "_post_with_retry",
        lambda payload: {
            "output": {
                "results": [
                    {"index": 1, "relevance_score": 0.91},
                    {"index": 0, "relevance_score": 0.22},
                ]
            }
        },
    )

    reranked = reranker.rerank("query", hits, top_k=2)

    assert [hit.chunk_id for hit in reranked] == ["b", "a"]
    assert reranked[0].rerank_score == 0.91
    assert "reranker" in reranked[0].retrieval_sources

    monkeypatch.setattr(
        reranker,
        "_post_with_retry",
        lambda payload: {"output": {"results": "invalid"}},
    )
    with pytest.raises(RerankerError):
        reranker.rerank("query", hits, top_k=2)


def test_reranker_skips_empty_candidates() -> None:
    reranker = DashScopeReranker(
        api_key="test-key",
        endpoint="https://example.invalid/rerank",
        model="gte-rerank-v2",
    )

    assert reranker.rerank("query", [], top_k=3) == []


class _FakeReranker:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail

    def rerank(self, query, hits, *, top_k):
        if self.fail:
            raise RerankerError("simulated reranker failure")
        return [
            replace(
                hit,
                similarity=0.9 - index * 0.1,
                rerank_score=0.9 - index * 0.1,
            )
            for index, hit in enumerate(reversed(hits[:top_k]))
        ]


class _FakeBM25:
    def warm(self, db, *, allowed_access_levels):
        return 2

    def retrieve(self, db, query, *, top_k, allowed_access_levels):
        return [make_hit("b"), make_hit("c")][:top_k]


def fake_dense(
    db,
    query_vector,
    *,
    top_k,
    minimum_similarity,
    allowed_access_levels,
):
    return [make_hit("a"), make_hit("b")][:top_k]


def test_pipeline_hybrid_rerank_and_fail_open() -> None:
    pipeline = HybridRetrievalPipeline(
        dense_retriever=fake_dense,
        bm25_retriever=_FakeBM25(),
        reranker=_FakeReranker(fail=True),
        candidate_k=5,
        rerank_candidate_k=5,
        rerank_fail_open=True,
    )

    result = pipeline.search(
        object(),
        "VPN 失败",
        options=make_options(RetrievalMode.HYBRID_RERANK),
        query_vector=[0.1] * 1024,
    )

    assert result.hits
    assert result.rerank_applied is False
    assert result.degraded is True
    assert "simulated" in result.error


def test_pipeline_reranker_strict_error_and_empty_access() -> None:
    pipeline = HybridRetrievalPipeline(
        dense_retriever=fake_dense,
        bm25_retriever=_FakeBM25(),
        reranker=_FakeReranker(fail=True),
        candidate_k=5,
        rerank_candidate_k=5,
        rerank_fail_open=False,
    )

    with pytest.raises(RerankerError):
        pipeline.search(
            object(),
            "VPN 失败",
            options=make_options(RetrievalMode.HYBRID_RERANK),
            query_vector=[0.1] * 1024,
        )

    empty_access = pipeline.search(
        object(),
        "VPN 失败",
        options=make_options(
            RetrievalMode.DENSE,
            access_levels=(),
        ),
    )
    assert empty_access.hits == ()
    assert empty_access.timings.total_ms >= 0


class _ExplodingEmbeddingClient:
    def embed_texts(self, texts):
        raise AssertionError("BM25 mode must not call embedding")


class _FixedEmbeddingClient:
    def embed_texts(self, texts):
        return [[0.1] * 1024 for _ in texts]


def test_bm25_mode_does_not_require_embedding() -> None:
    pipeline = HybridRetrievalPipeline(
        embedding_client=_ExplodingEmbeddingClient(),
        dense_retriever=fake_dense,
        bm25_retriever=_FakeBM25(),
    )

    result = pipeline.search(
        object(),
        "邮箱容量",
        options=make_options(RetrievalMode.BM25),
    )

    assert [hit.chunk_id for hit in result.hits] == ["b", "c"]
    assert result.timings.embedding_ms == 0.0
    assert result.candidate_counts["dense"] == 0


def test_pipeline_dense_and_hybrid_modes() -> None:
    pipeline = HybridRetrievalPipeline(
        embedding_client=_FixedEmbeddingClient(),
        dense_retriever=fake_dense,
        bm25_retriever=_FakeBM25(),
        candidate_k=5,
    )

    dense_result = pipeline.search(
        object(),
        "VPN 失败",
        options=make_options(RetrievalMode.DENSE, top_k=2),
    )
    hybrid_result = pipeline.search(
        object(),
        "VPN 失败",
        options=make_options(RetrievalMode.HYBRID, top_k=3),
    )

    assert [hit.chunk_id for hit in dense_result.hits] == ["a", "b"]
    assert dense_result.candidate_counts["bm25"] == 0
    assert {hit.chunk_id for hit in hybrid_result.hits} == {"a", "b", "c"}
    assert hybrid_result.timings.dense_ms >= 0
    assert hybrid_result.timings.bm25_ms >= 0


def test_invalid_pipeline_configuration() -> None:
    with pytest.raises(RetrievalError):
        HybridRetrievalPipeline(candidate_k=0)

    with pytest.raises(RetrievalError):
        HybridRetrievalPipeline(rrf_k=0)

    with pytest.raises(RetrievalError):
        coerce_retrieval_mode("unknown")
