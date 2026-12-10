from __future__ import annotations

import math
from collections.abc import Iterable, Sequence


def dedupe_preserving_order(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(values))


def recall_at_k(
    relevant_doc_ids: Sequence[str],
    ranked_doc_ids: Sequence[str],
    k: int,
) -> float:
    _validate_k(k)
    relevant = set(relevant_doc_ids)
    if not relevant:
        return 0.0

    retrieved = set(ranked_doc_ids[:k])
    return len(relevant & retrieved) / len(relevant)


def reciprocal_rank(
    relevant_doc_ids: Sequence[str],
    ranked_doc_ids: Sequence[str],
    *,
    k: int | None = None,
) -> float:
    relevant = set(relevant_doc_ids)
    ranked = ranked_doc_ids if k is None else ranked_doc_ids[:k]

    for rank, doc_id in enumerate(ranked, start=1):
        if doc_id in relevant:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(
    relevant_doc_ids: Sequence[str],
    ranked_doc_ids: Sequence[str],
    k: int,
) -> float:
    """计算二值相关标签的 NDCG@K，并按文档 ID 去重。"""

    _validate_k(k)
    relevant = set(relevant_doc_ids)
    if not relevant:
        return 0.0

    ranked = dedupe_preserving_order(ranked_doc_ids)[:k]
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, doc_id in enumerate(ranked, start=1)
        if doc_id in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )
    return dcg / idcg if idcg > 0 else 0.0


def _validate_k(k: int) -> None:
    if k < 1:
        raise ValueError("K 必须大于等于 1")
