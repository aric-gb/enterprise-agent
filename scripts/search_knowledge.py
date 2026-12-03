from __future__ import annotations

import argparse
import json

from app.db.session import SessionLocal
from app.services.knowledge_service import search_knowledge


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Search the simulated service desk knowledge base."
    )
    parser.add_argument("query", help="Question to search.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--minimum-similarity", type=float, default=0.0)
    parser.add_argument(
        "--access-level",
        action="append",
        dest="access_levels",
        help="Allowed access level; may be repeated.",
    )
    args = parser.parse_args()

    access_levels = args.access_levels or ["internal"]

    with SessionLocal() as db:
        hits = search_knowledge(
            db,
            args.query,
            top_k=args.top_k,
            minimum_similarity=args.minimum_similarity,
            allowed_access_levels=access_levels,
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
            "content": hit.content,
        }
        for hit in hits
    ]

    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
