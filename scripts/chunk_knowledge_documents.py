from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = PROJECT_ROOT / "data" / "documents" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "data" / "documents" / "chunks"
OUTPUT_PATH = OUTPUT_DIR / "knowledge_chunks.jsonl"
SUMMARY_PATH = OUTPUT_DIR / "chunk_manifest.json"

HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
MAX_CHUNK_CHARACTERS = 1_200
MIN_CHUNK_CHARACTERS = 40


@dataclass(frozen=True)
class Section:
    level: int
    title: str
    section_path: str
    content: str


def split_front_matter(text: str) -> tuple[dict[str, Any], str]:
    if not text.startswith("---\n"):
        raise ValueError("Markdown 文件缺少 YAML front matter")

    parts = text.split("---", 2)

    if len(parts) != 3:
        raise ValueError("Markdown front matter 没有正确结束")

    metadata = yaml.safe_load(parts[1])

    if not isinstance(metadata, dict):
        raise ValueError("YAML front matter 必须是对象")

    return metadata, parts[2].lstrip("\n")


def parse_sections(body: str) -> list[Section]:
    lines = body.splitlines()
    heading_stack: dict[int, str] = {}
    sections: list[Section] = []

    current_level = 0
    current_title = ""
    current_lines: list[str] = []
    in_code_block = False

    def flush_current_section() -> None:
        if current_level == 0 or not current_title:
            return

        # content = "\n".join(current_lines).strip()

        # # H1 中的内容主要是标题和模拟声明，不单独生成切片，
        # # 但 H1 会保留在后续 section_path 中。
        # if current_level == 1 or not content:
        #     return

        content = "\n".join(current_lines).strip()

        # current_lines[0] 是当前标题，后面的内容才是章节正文。
        section_body = "\n".join(current_lines[1:]).strip()

        # 只有标题、没有正文的父章节不生成切片。
        # H1 也只用于构造 section_path，不单独索引。
        if current_level == 1 or not section_body:
            return

        section_path = " > ".join(
            heading_stack[level]
            for level in sorted(heading_stack)
            if level <= current_level
        )

        sections.append(
            Section(
                level=current_level,
                title=current_title,
                section_path=section_path,
                content=content,
            )
        )

    for line in lines:
        if line.startswith("```"):
            in_code_block = not in_code_block

        match = None if in_code_block else HEADING_PATTERN.match(line)

        if match:
            flush_current_section()

            current_level = len(match.group(1))
            current_title = match.group(2).strip()

            for level in list(heading_stack):
                if level >= current_level:
                    del heading_stack[level]

            heading_stack[current_level] = current_title
            current_lines = [line]
            continue

        if current_level:
            current_lines.append(line)

    flush_current_section()
    return sections


def make_chunk_id(
    doc_id: str,
    version: str,
    section_path: str,
) -> str:
    identity = f"{doc_id}:{version}:{section_path}"
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]
    return f"{doc_id}:{digest}"


def build_chunks() -> list[dict[str, Any]]:
    if not SOURCE_DIR.exists():
        raise FileNotFoundError(f"目录不存在：{SOURCE_DIR}")

    source_files = sorted(SOURCE_DIR.glob("*.md"))

    if not source_files:
        raise FileNotFoundError(f"没有找到 Markdown：{SOURCE_DIR}")

    chunks: list[dict[str, Any]] = []

    for source_file in source_files:
        text = source_file.read_text(encoding="utf-8")
        metadata, body = split_front_matter(text)
        sections = parse_sections(body)

        doc_id = str(metadata["doc_id"])
        version = str(metadata["version"])

        if not sections:
            raise ValueError(f"{source_file.name} 没有生成任何切片")

        for chunk_index, section in enumerate(sections):
            content = section.content.strip()
            character_count = len(content)

            if character_count < MIN_CHUNK_CHARACTERS:
                raise ValueError(
                    f"{source_file.name} 的切片过短："
                    f"{section.section_path}，{character_count} 字符"
                )

            if character_count > MAX_CHUNK_CHARACTERS:
                raise ValueError(
                    f"{source_file.name} 的切片过长："
                    f"{section.section_path}，{character_count} 字符"
                )

            chunks.append(
                {
                    "chunk_id": make_chunk_id(
                        doc_id,
                        version,
                        section.section_path,
                    ),
                    "doc_id": doc_id,
                    "chunk_index": chunk_index,
                    "title": str(metadata["title"]),
                    "department": str(metadata["department"]),
                    "category": str(metadata["category"]),
                    "version": version,
                    "access_level": str(metadata["access_level"]),
                    "updated_at": str(metadata["updated_at"]),
                    "document_type": str(metadata["document_type"]),
                    "status": str(metadata["status"]),
                    "section_path": section.section_path,
                    "heading_level": section.level,
                    "content": content,
                    "character_count": character_count,
                    "source_file": source_file.name,
                }
            )

    chunk_ids = [chunk["chunk_id"] for chunk in chunks]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("生成了重复的 chunk_id")

    return chunks


def write_outputs(chunks: list[dict[str, Any]]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8", newline="\n") as file:
        for chunk in chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    doc_ids = {chunk["doc_id"] for chunk in chunks}
    character_counts = [chunk["character_count"] for chunk in chunks]

    summary = {
        "document_count": len(doc_ids),
        "chunk_count": len(chunks),
        "min_characters": min(character_counts),
        "max_characters": max(character_counts),
        "average_characters": round(
            sum(character_counts) / len(character_counts),
            2,
        ),
        "output": str(OUTPUT_PATH.relative_to(PROJECT_ROOT)),
    }

    SUMMARY_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    chunks = build_chunks()
    write_outputs(chunks)


if __name__ == "__main__":
    main()
