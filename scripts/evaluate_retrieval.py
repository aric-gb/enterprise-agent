from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from app.db.session import SessionLocal
from app.llm.embedding_client import get_embedding_client
from app.services.knowledge_service import search_knowledge_by_vector

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CASES_PATH = (
    PROJECT_ROOT / "data" / "documents" / "eval" / "retrieval_cases.jsonl"
)
REPORT_PATH = (
    PROJECT_ROOT / "data" / "documents" / "eval" / "retrieval_report.json"
)
EMBEDDING_BATCH_SIZE = 10


def load_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    with CASES_PATH.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                case = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"评测文件第 {line_number} 行不是合法 JSON"
                ) from exc

            cases.append(case)

    return cases


def evaluate(
    *,
    top_k: int,
    minimum_similarity: float,
) -> dict[str, Any]:
    cases = load_cases()
    queries = [str(case["query"]) for case in cases]
    client = get_embedding_client()
    vectors: list[list[float]] = []

    for start in range(0, len(queries), EMBEDDING_BATCH_SIZE):
        vectors.extend(
            client.embed_texts(
                queries[start : start + EMBEDDING_BATCH_SIZE]
            )
        )

    results: list[dict[str, Any]] = []

    with SessionLocal() as db:
        for case, vector in zip(cases, vectors, strict=True):
            hits = search_knowledge_by_vector(
                db,
                vector,
                top_k=top_k,
                minimum_similarity=minimum_similarity,
                allowed_access_levels=("internal",),
            )
            actual_doc_ids = [hit.doc_id for hit in hits]
            expected_doc_ids = list(case["expected_doc_ids"])

            if case["kind"] == "answerable":
                first_relevant_rank = next(
                    (
                        rank
                        for rank, doc_id in enumerate(actual_doc_ids, start=1)
                        if doc_id in expected_doc_ids
                    ),
                    None,
                )
                recall_at_k = first_relevant_rank is not None
                reciprocal_rank = (
                    1.0 / first_relevant_rank
                    if first_relevant_rank is not None
                    else 0.0
                )
                passed = recall_at_k
            else:
                first_relevant_rank = None
                recall_at_k = None
                reciprocal_rank = 0.0
                passed = not actual_doc_ids

            results.append(
                {
                    "case_id": case["case_id"],
                    "query": case["query"],
                    "kind": case["kind"],
                    "expected_doc_ids": expected_doc_ids,
                    "actual_doc_ids": actual_doc_ids,
                    "top_similarity": (
                        round(hits[0].similarity, 4) if hits else None
                    ),
                    "passed": passed,
                    "first_relevant_rank": first_relevant_rank,
                    "reciprocal_rank": round(reciprocal_rank, 4),
                }
            )

    answerable_results = [
        result for result in results if result["kind"] == "answerable"
    ]
    no_answer_results = [
        result for result in results if result["kind"] == "no_answer"
    ]
    by_document: dict[str, dict[str, float | int]] = {}

    for result in answerable_results:
        for doc_id in result["expected_doc_ids"]:
            bucket = by_document.setdefault(
                doc_id,
                {
                    "case_count": 0,
                    "recall_count": 0,
                    "top1_count": 0,
                },
            )
            bucket["case_count"] = int(bucket["case_count"]) + 1

            if result["passed"]:
                bucket["recall_count"] = int(bucket["recall_count"]) + 1

            if result["first_relevant_rank"] == 1:
                bucket["top1_count"] = int(bucket["top1_count"]) + 1

    for bucket in by_document.values():
        case_count = int(bucket["case_count"])
        bucket["recall_at_k"] = round(
            int(bucket["recall_count"]) / case_count,
            4,
        )
        bucket["top1_accuracy"] = round(
            int(bucket["top1_count"]) / case_count,
            4,
        )

    recall_at_k = (
        sum(result["passed"] for result in answerable_results)
        / len(answerable_results)
    )
    mean_reciprocal_rank = (
        sum(result["reciprocal_rank"] for result in answerable_results)
        / len(answerable_results)
    )
    top1_accuracy = (
        sum(
            result["first_relevant_rank"] == 1
            for result in answerable_results
        )
        / len(answerable_results)
    )
    refusal_accuracy = (
        sum(result["passed"] for result in no_answer_results)
        / len(no_answer_results)
    )

    summary = {
        "case_count": len(results),
        "answerable_count": len(answerable_results),
        "no_answer_count": len(no_answer_results),
        "top_k": top_k,
        "minimum_similarity": minimum_similarity,
        f"recall_at_{top_k}": round(recall_at_k, 4),
        "top1_accuracy": round(top1_accuracy, 4),
        "mean_reciprocal_rank": round(mean_reciprocal_rank, 4),
        "no_answer_refusal_accuracy": round(refusal_accuracy, 4),
        "by_document": by_document,
        "failed_cases": [
            result["case_id"]
            for result in results
            if not result["passed"]
        ],
    }

    report = {
        "summary": summary,
        "results": results,
    }
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate knowledge retrieval quality."
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--minimum-similarity",
        type=float,
        default=0.45,
    )
    args = parser.parse_args()

    summary = evaluate(
        top_k=args.top_k,
        minimum_similarity=args.minimum_similarity,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    recall_key = f"recall_at_{args.top_k}"
    if (
        summary[recall_key] < 0.8
        or summary["no_answer_refusal_accuracy"] < 0.75
    ):
        return 1

    return 0


if __name__ == "__main__":
    from scripts.evaluate_retrieval_all import main as unified_main

    raise SystemExit(unified_main())
