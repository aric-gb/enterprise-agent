from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import dataclass
from typing import Sequence

from rank_bm25 import BM25L
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import KnowledgeChunk, KnowledgeDocument
from app.retrieval.models import KnowledgeHit, RetrievalError
from app.retrieval.tokenization import tokenize_text


@dataclass(frozen=True)
class _BM25Entry:
    chunk_id: str
    doc_id: str
    title: str
    version: str
    section_path: str
    content: str
    access_level: str


@dataclass(frozen=True)
class _BM25Snapshot:
    fingerprint: str
    entries: tuple[_BM25Entry, ...]
    index: BM25L | None


class DatabaseBM25Retriever:
    """从 PostgreSQL 当前知识切片构建可失效的内存 BM25 索引。"""

    def __init__(
        self,
        *,
        title_weight: int = 2,
        cache_size: int = 8,
    ) -> None:
        if title_weight < 1:
            raise RetrievalError("BM25 标题权重必须大于等于 1")

        if cache_size < 1:
            raise RetrievalError("BM25 缓存数量必须大于等于 1")

        self.title_weight = title_weight
        self.cache_size = cache_size
        self._cache: OrderedDict[str, _BM25Snapshot] = OrderedDict()

    def clear_cache(self) -> None:
        self._cache.clear()

    def warm(
        self,
        db: Session,
        *,
        allowed_access_levels: Sequence[str],
    ) -> int:
        snapshot = self._get_snapshot(
            db,
            allowed_access_levels=allowed_access_levels,
        )
        return len(snapshot.entries)

    def retrieve(
        self,
        db: Session,
        query: str,
        *,
        top_k: int,
        allowed_access_levels: Sequence[str],
    ) -> list[KnowledgeHit]:
        if not 1 <= top_k <= 100:
            raise RetrievalError("BM25 候选数必须在 1 到 100 之间")

        query_tokens = tokenize_text(query)
        if not query_tokens:
            return []

        snapshot = self._get_snapshot(
            db,
            allowed_access_levels=allowed_access_levels,
        )
        if snapshot.index is None or not snapshot.entries:
            return []

        raw_scores = [
            max(0.0, float(score))
            for score in snapshot.index.get_scores(query_tokens)
        ]
        max_score = max(raw_scores, default=0.0)
        if max_score <= 0.0:
            return []

        ranked_indices = sorted(
            range(len(snapshot.entries)),
            key=lambda index: (
                -raw_scores[index],
                snapshot.entries[index].chunk_id,
            ),
        )

        hits: list[KnowledgeHit] = []
        for index in ranked_indices:
            raw_score = raw_scores[index]
            if raw_score <= 0.0:
                break

            entry = snapshot.entries[index]
            hits.append(
                KnowledgeHit(
                    chunk_id=entry.chunk_id,
                    doc_id=entry.doc_id,
                    title=entry.title,
                    version=entry.version,
                    section_path=entry.section_path,
                    content=entry.content,
                    access_level=entry.access_level,
                    similarity=min(1.0, raw_score / max_score),
                    bm25_score=raw_score,
                    retrieval_sources=("bm25",),
                )
            )

            if len(hits) >= top_k:
                break

        return hits

    def _get_snapshot(
        self,
        db: Session,
        *,
        allowed_access_levels: Sequence[str],
    ) -> _BM25Snapshot:
        allowed_levels = tuple(sorted(dict.fromkeys(allowed_access_levels)))
        if not allowed_levels:
            return _BM25Snapshot("empty-access", (), None)

        fingerprint = self._database_fingerprint(db, allowed_levels)
        cache_key = f"{fingerprint}|{','.join(allowed_levels)}"

        cached = self._cache.get(cache_key)
        if cached is not None:
            self._cache.move_to_end(cache_key)
            return cached

        snapshot = self._build_snapshot(
            db,
            fingerprint=fingerprint,
            allowed_levels=allowed_levels,
        )
        self._cache[cache_key] = snapshot
        self._cache.move_to_end(cache_key)

        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)

        return snapshot

    def _database_fingerprint(
        self,
        db: Session,
        allowed_levels: Sequence[str],
    ) -> str:
        statement = (
            select(
                KnowledgeDocument.doc_id,
                KnowledgeDocument.chunks_hash,
                KnowledgeDocument.indexed_at,
            )
            .where(
                KnowledgeDocument.status == "active",
                KnowledgeDocument.access_level.in_(allowed_levels),
            )
            .order_by(KnowledgeDocument.doc_id)
        )
        rows = db.execute(statement).all()
        raw = "|".join(
            f"{doc_id}:{chunks_hash}:{indexed_at.isoformat()}"
            for doc_id, chunks_hash, indexed_at in rows
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _build_snapshot(
        self,
        db: Session,
        *,
        fingerprint: str,
        allowed_levels: Sequence[str],
    ) -> _BM25Snapshot:
        statement = (
            select(
                KnowledgeChunk.chunk_id,
                KnowledgeChunk.doc_id,
                KnowledgeChunk.section_path,
                KnowledgeChunk.content,
                KnowledgeDocument.title,
                KnowledgeDocument.version,
                KnowledgeDocument.access_level,
            )
            .join(
                KnowledgeDocument,
                KnowledgeDocument.doc_id == KnowledgeChunk.doc_id,
            )
            .where(
                KnowledgeDocument.status == "active",
                KnowledgeDocument.access_level.in_(allowed_levels),
            )
            .order_by(KnowledgeChunk.chunk_id)
        )
        rows = db.execute(statement).all()
        entries = tuple(
            _BM25Entry(
                chunk_id=chunk_id,
                doc_id=doc_id,
                section_path=section_path,
                content=content,
                title=title,
                version=version,
                access_level=access_level,
            )
            for (
                chunk_id,
                doc_id,
                section_path,
                content,
                title,
                version,
                access_level,
            ) in rows
        )

        if not entries:
            return _BM25Snapshot(fingerprint, entries, None)

        corpus = [
            (
                tokenize_text(entry.title) * self.title_weight
                + tokenize_text(entry.section_path)
                + tokenize_text(entry.content)
            )
            for entry in entries
        ]
        # BM25L 对当前中文长切片和较小语料更稳定，仍是标准 BM25 变体。
        index = BM25L(corpus) if any(corpus) else None
        return _BM25Snapshot(fingerprint, entries, index)
