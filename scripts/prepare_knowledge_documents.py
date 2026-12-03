from __future__ import annotations

import hashlib
import ipaddress
import json
import re
from datetime import date
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    ValidationError,
    field_validator,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DOCUMENTS_DIR = BASE_DIR / "data" / "documents"
SOURCE_DIR = DOCUMENTS_DIR / "markdown"
PROCESSED_DIR = DOCUMENTS_DIR / "processed"
MANIFEST_PATH = PROCESSED_DIR / "manifest.json"
REPORT_PATH = PROCESSED_DIR / "validation_report.json"

EXPECTED_DOCUMENT_COUNT = 12
MIN_BODY_CHARACTERS = 1_500
FILENAME_PATTERN = re.compile(r"^\d{2}-[a-z0-9]+(?:-[a-z0-9]+)*\.md$")
HEADING_PATTERN = re.compile(r"^#{1,6}\s+\S", re.MULTILINE)

ALLOWED_EMAIL_DOMAINS = {"example.com", "demo.local"}
ALLOWED_TEST_NETWORKS = (
    ipaddress.ip_network("192.0.2.0/24"),
    ipaddress.ip_network("198.51.100.0/24"),
    ipaddress.ip_network("203.0.113.0/24"),
)

EMAIL_PATTERN = re.compile(
    r"(?<![\w.+-])"
    r"[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})"
)
PHONE_PATTERN = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
ID_CARD_PATTERN = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")
IPV4_PATTERN = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")
PRIVATE_KEY_PATTERN = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")
JWT_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_-])"
    r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"
)
SECRET_ASSIGNMENT_PATTERN = re.compile(
    r"(?i)\b(?:password|passwd|secret|api[_-]?key|access[_-]?token)"
    r"\s*[:=]\s*[\"']?[^\s\"']{6,}"
)


class SourceReference(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    title: str = Field(min_length=1)
    url: HttpUrl


class DocumentMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    doc_id: str = Field(pattern=r"^kb-[a-z0-9]+(?:-[a-z0-9]+)*$")
    title: str = Field(min_length=2)
    department: Literal["信息技术部", "研发部"]
    category: Literal[
        "网络",
        "邮件",
        "身份与账号",
        "权限管理",
        "生产安全",
        "数据库",
        "备份与恢复",
        "服务管理",
        "终端与办公",
    ]
    version: str = Field(pattern=r"^\d+\.\d+$")
    access_level: Literal["public", "internal", "restricted"]
    updated_at: date
    document_type: Literal["procedure", "policy", "guide", "standard"]
    owner: str = Field(min_length=2)
    source_type: Literal["synthetic"]
    is_simulated: Literal[True]
    contains_real_pii: Literal[False]
    status: Literal["draft", "active", "retired"]
    keywords: list[str] = Field(min_length=1)
    synthetic_notice: str = Field(min_length=10)
    source_refs: list[SourceReference]

    @field_validator("keywords")
    @classmethod
    def validate_keywords(cls, values: list[str]) -> list[str]:
        cleaned = [value.strip() for value in values]

        if any(not value for value in cleaned):
            raise ValueError("keywords 不能包含空字符串")

        if len(cleaned) != len(set(cleaned)):
            raise ValueError("keywords 不能重复")

        return cleaned


def _line_number(text: str, position: int) -> int:
    return text.count("\n", 0, position) + 1


def split_front_matter(text: str) -> tuple[str, str]:
    if not text.startswith("---\n"):
        raise ValueError("文件第一行必须是 YAML front matter 起始标记 ---")

    parts = text.split("---", 2)

    if len(parts) != 3:
        raise ValueError("缺少 YAML front matter 结束标记 ---")

    return parts[1].strip(), parts[2].lstrip("\n")


def normalize_markdown(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.lstrip("\ufeff")
    normalized = normalized.replace("\u00a0", " ")
    normalized = "\n".join(line.rstrip() for line in normalized.split("\n"))
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.rstrip() + "\n"


def scan_sensitive_patterns(text: str) -> list[str]:
    errors: list[str] = []

    for match in EMAIL_PATTERN.finditer(text):
        domain = match.group(1).lower()
        if domain not in ALLOWED_EMAIL_DOMAINS:
            errors.append(
                f"第 {_line_number(text, match.start())} 行使用了未批准的邮箱域名：{domain}"
            )

    for match in PHONE_PATTERN.finditer(text):
        errors.append(f"第 {_line_number(text, match.start())} 行疑似包含手机号")

    for match in ID_CARD_PATTERN.finditer(text):
        errors.append(f"第 {_line_number(text, match.start())} 行疑似包含身份证号")

    for match in IPV4_PATTERN.finditer(text):
        address = ipaddress.ip_address(match.group(0))
        if not any(address in network for network in ALLOWED_TEST_NETWORKS):
            errors.append(
                f"第 {_line_number(text, match.start())} 行包含非 RFC 示例 IP：{address}"
            )

    pattern_checks = (
        (PRIVATE_KEY_PATTERN, "疑似包含私钥"),
        (JWT_PATTERN, "疑似包含 JWT Token"),
        (SECRET_ASSIGNMENT_PATTERN, "疑似包含凭据赋值"),
    )

    for pattern, message in pattern_checks:
        for match in pattern.finditer(text):
            errors.append(f"第 {_line_number(text, match.start())} 行{message}")

    return errors


def validate_source_reference_urls(
    metadata: DocumentMetadata,
) -> list[str]:
    warnings: list[str] = []

    for source in metadata.source_refs:
        parsed = urlparse(str(source.url))
        if parsed.scheme != "https":
            warnings.append(f"{metadata.doc_id} 的参考资料不是 HTTPS：{source.url}")

    if not metadata.source_refs:
        warnings.append(f"{metadata.doc_id} 没有公开参考资料")

    return warnings


def validate_document(
    path: Path,
    *,
    seen_doc_ids: set[str],
    seen_titles: set[str],
) -> tuple[DocumentMetadata, str, list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    if not FILENAME_PATTERN.fullmatch(path.name):
        errors.append("文件名必须使用两位序号和英文短横线格式")

    try:
        raw_text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise ValueError("文件不是 UTF-8 编码") from None

    front_matter, body = split_front_matter(raw_text)

    try:
        metadata_payload = yaml.safe_load(front_matter)
    except yaml.YAMLError as exc:
        raise ValueError(f"YAML 解析失败：{exc}") from exc

    if not isinstance(metadata_payload, dict):
        raise ValueError("YAML front matter 必须是对象")

    metadata = DocumentMetadata.model_validate(metadata_payload)
    normalized_text = normalize_markdown(raw_text)
    normalized_front_matter, normalized_body = split_front_matter(normalized_text)

    if normalized_front_matter != normalize_markdown(front_matter).strip():
        warnings.append("规范化后 YAML 内容发生变化，请检查空白字符")

    if metadata.doc_id in seen_doc_ids:
        errors.append(f"doc_id 重复：{metadata.doc_id}")
    seen_doc_ids.add(metadata.doc_id)

    if metadata.title in seen_titles:
        errors.append(f"标题重复：{metadata.title}")
    seen_titles.add(metadata.title)

    if metadata.synthetic_notice not in normalized_body:
        errors.append("正文缺少与 YAML synthetic_notice 一致的模拟资料声明")

    if f"# {metadata.title}" not in normalized_body:
        errors.append("正文缺少与 title 一致的 H1 标题")

    if len(normalized_body) < MIN_BODY_CHARACTERS:
        errors.append(
            f"正文少于 {MIN_BODY_CHARACTERS} 个字符，当前为 {len(normalized_body)}"
        )

    headings = HEADING_PATTERN.findall(normalized_body)
    if len(headings) < 6:
        warnings.append(f"标题数量较少，当前为 {len(headings)}")

    for required_term in ("适用范围", "安全", "升级", "变更记录"):
        if required_term not in normalized_body:
            errors.append(f"正文缺少必要主题：{required_term}")

    errors.extend(scan_sensitive_patterns(normalized_text))
    warnings.extend(validate_source_reference_urls(metadata))

    return metadata, normalized_text, errors, warnings


def prepare_documents() -> dict[str, Any]:
    if not SOURCE_DIR.exists():
        raise FileNotFoundError(f"知识文档目录不存在：{SOURCE_DIR}")

    source_files = sorted(SOURCE_DIR.glob("*.md"))
    errors: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []
    valid_documents: list[tuple[Path, DocumentMetadata, str]] = []
    seen_doc_ids: set[str] = set()
    seen_titles: set[str] = set()

    for path in source_files:
        try:
            metadata, normalized_text, document_errors, document_warnings = (
                validate_document(
                    path,
                    seen_doc_ids=seen_doc_ids,
                    seen_titles=seen_titles,
                )
            )
        except (ValueError, ValidationError) as exc:
            errors.append({"file": path.name, "message": str(exc)})
            continue

        errors.extend(
            {"file": path.name, "message": message}
            for message in document_errors
        )
        warnings.extend(
            {"file": path.name, "message": message}
            for message in document_warnings
        )

        if not document_errors:
            valid_documents.append((path, metadata, normalized_text))

    if len(source_files) != EXPECTED_DOCUMENT_COUNT:
        errors.append(
            {
                "file": SOURCE_DIR.name,
                "message": (
                    f"文档数量应为 {EXPECTED_DOCUMENT_COUNT}，"
                    f"当前为 {len(source_files)}"
                ),
            }
        )

    validation_status = "passed" if not errors else "failed"
    report = {
        "schema_version": "1.0",
        "status": validation_status,
        "expected_document_count": EXPECTED_DOCUMENT_COUNT,
        "document_count": len(source_files),
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors,
        "warnings": warnings,
    }

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    if errors:
        return report

    manifest_documents: list[dict[str, Any]] = []

    for path, metadata, normalized_text in valid_documents:
        processed_path = PROCESSED_DIR / path.name
        processed_path.write_text(normalized_text, encoding="utf-8")

        metadata_json = metadata.model_dump(mode="json")
        metadata_json["source_file"] = f"markdown/{path.name}"
        metadata_json["processed_file"] = f"processed/{path.name}"
        metadata_json["sha256"] = hashlib.sha256(
            normalized_text.encode("utf-8")
        ).hexdigest()
        metadata_json["characters"] = len(normalized_text)
        metadata_json["lines"] = normalized_text.count("\n")
        metadata_json["heading_count"] = len(
            HEADING_PATTERN.findall(normalized_text)
        )
        manifest_documents.append(metadata_json)

    manifest = {
        "schema_version": "1.0",
        "source_directory": "data/documents/markdown",
        "processed_directory": "data/documents/processed",
        "document_count": len(manifest_documents),
        "documents": manifest_documents,
    }
    MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    return report


def main() -> int:
    try:
        report = prepare_documents()
    except (FileNotFoundError, ValueError) as exc:
        print(f"knowledge preparation failed: {exc}")
        return 1

    summary = {
        "status": report["status"],
        "document_count": report["document_count"],
        "error_count": report["error_count"],
        "warning_count": report["warning_count"],
        "report": str(REPORT_PATH.relative_to(BASE_DIR)),
    }

    if report["status"] == "passed":
        summary["manifest"] = str(MANIFEST_PATH.relative_to(BASE_DIR))

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())

