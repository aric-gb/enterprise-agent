from __future__ import annotations

import math

import pytest

from evaluation.retrieval_metrics import (
    dedupe_preserving_order,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_dedupe_preserving_order() -> None:
    assert dedupe_preserving_order(["a", "b", "a", "c", "b"]) == [
        "a",
        "b",
        "c",
    ]


def test_recall_and_mrr_with_known_ranks() -> None:
    relevant = ["a", "b"]
    ranked = ["a", "x", "b"]

    assert recall_at_k(relevant, ranked, 1) == 0.5
    assert recall_at_k(relevant, ranked, 2) == 0.5
    assert recall_at_k(relevant, ranked, 3) == 1.0
    assert reciprocal_rank(relevant, ranked, k=3) == 1.0
    assert reciprocal_rank(["b"], ranked, k=3) == pytest.approx(1 / 3)
    assert reciprocal_rank(["missing"], ranked) == 0.0


def test_ndcg_binary_label_known_value() -> None:
    ranked = ["x", "a"]
    expected = 1.0 / math.log2(3)

    assert ndcg_at_k(["a"], ranked, 2) == pytest.approx(expected)
    assert ndcg_at_k(["a"], ranked, 1) == 0.0
    assert ndcg_at_k([], ranked, 2) == 0.0


def test_ndcg_multiple_relevant_documents() -> None:
    ranked = ["a", "x", "b"]
    ideal = 1.0 + 1.0 / math.log2(3)
    actual = 1.0 + 1.0 / math.log2(4)

    assert ndcg_at_k(["a", "b"], ranked, 3) == pytest.approx(
        actual / ideal
    )
    assert ndcg_at_k(["a", "b"], ranked, 2) == pytest.approx(1.0 / ideal)


def test_metric_k_validation() -> None:
    with pytest.raises(ValueError):
        recall_at_k(["a"], ["a"], 0)

    with pytest.raises(ValueError):
        ndcg_at_k(["a"], ["a"], 0)
