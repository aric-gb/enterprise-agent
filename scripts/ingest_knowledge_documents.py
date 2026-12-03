from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import (
    KNOWLEDGE_EMBEDDING_DIMENSIONS,
    KnowledgeChunk,
    KnowledgeDocument,
)
from app.db.session import SessionLocal
from app.llm.embedding_client import get_embedding_client

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHUNKS_PATH = (
    PROJECT_ROOT / "data" / "documents" / "chunks" / "knowledge_chunks.jsonl"
)
MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "documents" / "processed" / "manifest.json"
)

EMBEDDING_BATCH_SIZE = 10
REQUIRED_CHUNK_FIELDS = {
    "chunk_id",
    "doc_id",
    "chunk_index",
    "section_path",
    "heading_level",
    "content",
    "character_count",
    "source_file",
}


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_manifest() -> dict[str, dict[str, Any]]:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"文档清单不存在：{MANIFEST_PATH}")

    payload = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    documents = payload.get("documents", [])

    if not isinstance(documents, list):
        raise ValueError("manifest.json 中的 documents 必须是列表")

    result = {document["doc_id"]: document for document in documents}

    if len(result) != len(documents):
        raise ValueError("manifest.json 中存在重复 doc_id")

    return result


def load_chunks() -> dict[str, list[dict[str, Any]]]:
    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(f"切片文件不存在：{CHUNKS_PATH}")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)

    with CHUNKS_PATH.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                chunk = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"切片文件第 {line_number} 行不是合法 JSON"
                ) from exc

            missing_fields = REQUIRED_CHUNK_FIELDS - set(chunk)
            if missing_fields:
                raise ValueError(
                    f"切片文件第 {line_number} 行缺少字段："
                    f"{sorted(missing_fields)}"
                )

            grouped[str(chunk["doc_id"])].append(chunk)

    for doc_chunks in grouped.values():
        doc_chunks.sort(key=lambda chunk: int(chunk["chunk_index"]))

    return dict(grouped)


def chunks_hash(chunks: list[dict[str, Any]]) -> str:
    canonical = json.dumps(
        chunks,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return _sha256(canonical)


def should_skip_document(
    document: KnowledgeDocument | None,
    *,
    source_hash: str,
    current_chunks_hash: str,
    embedding_model: str,
    embedding_dimensions: int,
    force: bool,
) -> bool:
    if force or document is None:
        return False

    return (
        document.source_hash == source_hash
        and document.chunks_hash == current_chunks_hash
        and document.embedding_model == embedding_model
        and document.embedding_dimensions == embedding_dimensions
    )


def embed_chunks(
    chunk_texts: list[str],
    embed_texts,
) -> list[list[float]]:
    vectors: list[list[float]] = []

    for start in range(0, len(chunk_texts), EMBEDDING_BATCH_SIZE):
        batch = chunk_texts[start : start + EMBEDDING_BATCH_SIZE]
        batch_vectors = embed_texts(batch)
        vectors.extend(batch_vectors)
        print(
            f"embedded_batch={start // EMBEDDING_BATCH_SIZE + 1} "
            f"size={len(batch)}"
        )

    return vectors


def get_existing_document(
    session: Session,
    doc_id: str,
) -> KnowledgeDocument | None:
    return session.scalar(
        select(KnowledgeDocument).where(
            KnowledgeDocument.doc_id == doc_id
        )
    )


def write_document(
    session: Session,
    *,
    manifest_item: dict[str, Any],
    chunks: list[dict[str, Any]],
    vectors: list[list[float]],
    embedding_model: str,
    embedding_dimensions: int,
) -> None:
    existing = get_existing_document(
        session,
        manifest_item["doc_id"],
    )

    if existing is not None:
        session.delete(existing)
        session.flush()

    document = KnowledgeDocument(
        doc_id=str(manifest_item["doc_id"]),
        title=str(manifest_item["title"]),
        department=str(manifest_item["department"]),
        category=str(manifest_item["category"]),
        version=str(manifest_item["version"]),
        access_level=str(manifest_item["access_level"]),
        updated_at=date.fromisoformat(str(manifest_item["updated_at"])),
        document_type=str(manifest_item["document_type"]),
        owner=str(manifest_item["owner"]),
        status=str(manifest_item["status"]),
        source_file=str(manifest_item["source_file"]),
        source_hash=str(manifest_item["sha256"]),
        chunks_hash=chunks_hash(chunks),
        embedding_model=embedding_model,
        embedding_dimensions=embedding_dimensions,
    )
    session.add(document)
    session.flush()

    for chunk, vector in zip(chunks, vectors, strict=True):
        session.add(
            KnowledgeChunk(
                chunk_id=str(chunk["chunk_id"]),
                doc_id=document.doc_id,
                chunk_index=int(chunk["chunk_index"]),
                section_path=str(chunk["section_path"]),
                heading_level=int(chunk["heading_level"]),
                content=str(chunk["content"]),
                content_hash=_sha256(str(chunk["content"])),
                character_count=int(chunk["character_count"]),
                embedding=vector,
            )
        )

    session.commit()


def ingest_documents(force: bool = False) -> dict[str, int]:
    manifest = load_manifest()
    chunks_by_doc = load_chunks()

    manifest_ids = set(manifest)
    chunk_ids = set(chunks_by_doc)

    if manifest_ids != chunk_ids:
        missing_chunks = sorted(manifest_ids - chunk_ids)
        unknown_docs = sorted(chunk_ids - manifest_ids)
        raise ValueError(
            "清单与切片中的 doc_id 不一致："
            f"missing_chunks={missing_chunks}, "
            f"unknown_docs={unknown_docs}"
        )

    embedding_client = get_embedding_client()

    if embedding_client.dimensions != KNOWLEDGE_EMBEDDING_DIMENSIONS:
        raise ValueError(
            "Embedding 配置维度与数据库向量维度不一致："
            f"config={embedding_client.dimensions}, "
            f"database={KNOWLEDGE_EMBEDDING_DIMENSIONS}"
        )

    stats = {
        "created": 0,
        "updated": 0,
        "skipped": 0,
        "chunks_written": 0,
    }

    for doc_id in sorted(manifest_ids):
        manifest_item = manifest[doc_id]
        chunks = chunks_by_doc[doc_id]
        current_chunks_hash = chunks_hash(chunks)

        with SessionLocal() as session:
            existing = get_existing_document(session, doc_id)

            if should_skip_document(
                existing,
                source_hash=str(manifest_item["sha256"]),
                current_chunks_hash=current_chunks_hash,
                embedding_model=embedding_client.model,
                embedding_dimensions=embedding_client.dimensions,
                force=force,
            ):
                stats["skipped"] += 1
                print(f"skip doc_id={doc_id}")
                continue

        print(
            f"embed doc_id={doc_id} chunks={len(chunks)}"
        )
        vectors = embed_chunks(
            [str(chunk["content"]) for chunk in chunks],
            embedding_client.embed_texts,
        )

        with SessionLocal() as session:
            write_document(
                session,
                manifest_item=manifest_item,
                chunks=chunks,
                vectors=vectors,
                embedding_model=embedding_client.model,
                embedding_dimensions=embedding_client.dimensions,
            )

        if existing is None:
            stats["created"] += 1
        else:
            stats["updated"] += 1
        stats["chunks_written"] += len(chunks)
        print(f"stored doc_id={doc_id} chunks={len(chunks)}")

    return stats


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Embed and upsert simulated knowledge documents."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-embed and replace all documents even when hashes match.",
    )
    args = parser.parse_args()

    stats = ingest_documents(force=args.force)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
