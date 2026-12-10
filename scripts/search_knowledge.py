from __future__ import annotations

import argparse
import json

from app.db.session import SessionLocal
from app.services.knowledge_service import search_knowledge_with_trace


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Search the simulated service desk knowledge base."
    )
    parser.add_argument("query", help="Question to search.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--minimum-similarity", type=float, default=0.0)
    parser.add_argument(
        "--mode",
        choices=("dense", "bm25", "hybrid", "hybrid_rerank"),
        default=None,
        help="Override RAG_RETRIEVAL_MODE for this query.",
    )
    parser.add_argument(
        "--access-level",
        action="append",
        dest="access_levels",
        help="Allowed access level; may be repeated.",
    )
    args = parser.parse_args()

    access_levels = args.access_levels or ["internal"]

    with SessionLocal() as db:
        result = search_knowledge_with_trace(
            db,
            args.query,
            top_k=args.top_k,
            minimum_similarity=args.minimum_similarity,
            allowed_access_levels=access_levels,
            retrieval_mode=args.mode,
        )

    output = [
        {
            "chunk_id": hit.chunk_id,
            "doc_id": hit.doc_id,
            "title": hit.title,
            "version": hit.version,
            "section_path": hit.section_path,
            "access_level": hit.access_level,
            "similarity": round(hit.similarity, 4),
            "dense_score": (
                round(hit.dense_score, 4)
                if hit.dense_score is not None
                else None
            ),
            "bm25_score": (
                round(hit.bm25_score, 4)
                if hit.bm25_score is not None
                else None
            ),
            "rrf_score": (
                round(hit.rrf_score, 6)
                if hit.rrf_score is not None
                else None
            ),
            "rerank_score": (
                round(hit.rerank_score, 4)
                if hit.rerank_score is not None
                else None
            ),
            "retrieval_sources": list(hit.retrieval_sources),
            "content": hit.content,
        }
        for hit in result.hits
    ]

    print(
        json.dumps(
            {
                "mode": result.mode.value,
                "timings_ms": result.timings.as_dict(),
                "candidate_counts": dict(result.candidate_counts),
                "rerank_applied": result.rerank_applied,
                "degraded": result.degraded,
                "error": result.error,
                "hits": output,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
