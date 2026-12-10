from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Mapping


class RetrievalMode(StrEnum):
    DENSE = "dense"
    BM25 = "bm25"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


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

    # 以下字段为混合检索保留诊断信息；默认值保证旧调用方仍可直接构造。
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    retrieval_sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class RetrievalOptions:
    mode: RetrievalMode
    top_k: int
    minimum_similarity: float
    allowed_access_levels: tuple[str, ...]


@dataclass
class RetrievalTimings:
    embedding_ms: float = 0.0
    dense_ms: float = 0.0
    bm25_ms: float = 0.0
    fusion_ms: float = 0.0
    rerank_ms: float = 0.0
    total_ms: float = 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "embedding": round(self.embedding_ms, 3),
            "dense": round(self.dense_ms, 3),
            "bm25": round(self.bm25_ms, 3),
            "fusion": round(self.fusion_ms, 3),
            "rerank": round(self.rerank_ms, 3),
            "total": round(self.total_ms, 3),
        }


@dataclass
class RetrievalResult:
    hits: tuple[KnowledgeHit, ...]
    mode: RetrievalMode
    timings: RetrievalTimings
    candidate_counts: Mapping[str, int] = field(default_factory=dict)
    rerank_applied: bool = False
    degraded: bool = False
    error: str = ""


class RetrievalError(RuntimeError):
    """检索管线输入、配置或执行失败。"""


def coerce_retrieval_mode(value: str) -> RetrievalMode:
    try:
        return RetrievalMode(value.strip().lower())
    except ValueError as exc:
        supported = ", ".join(mode.value for mode in RetrievalMode)
        raise RetrievalError(
            f"不支持的检索模式：{value!r}，可选值为 {supported}"
        ) from exc
