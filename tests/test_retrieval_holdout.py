from __future__ import annotations

import hashlib
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = PROJECT_ROOT / "data" / "documents" / "eval"
HOLDOUT_PATH = EVAL_DIR / "retrieval_holdout_v1.jsonl"
MANIFEST_PATH = EVAL_DIR / "retrieval_holdout_v1.manifest.json"
DEV_PATH = EVAL_DIR / "retrieval_cases.jsonl"
CORPUS_MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "documents" / "processed" / "manifest.json"
)


def _load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_holdout_dataset_matches_its_frozen_manifest() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    cases = _load_jsonl(HOLDOUT_PATH)
    digest = hashlib.sha256(HOLDOUT_PATH.read_bytes()).hexdigest()

    assert digest == manifest["dataset_sha256"]
    assert len(cases) == manifest["case_count"] == 24
    assert len({case["case_id"] for case in cases}) == len(cases)
    assert len({case["query"] for case in cases}) == len(cases)
    assert sum(case["kind"] == "answerable" for case in cases) == 18
    assert sum(case["kind"] == "no_answer" for case in cases) == 6


def test_holdout_labels_are_valid_and_independent() -> None:
    cases = _load_jsonl(HOLDOUT_PATH)
    development_queries = {
        case["query"] for case in _load_jsonl(DEV_PATH)
    }
    corpus_manifest = json.loads(
        CORPUS_MANIFEST_PATH.read_text(encoding="utf-8")
    )
    valid_doc_ids = {
        document["doc_id"]
        for document in corpus_manifest["documents"]
    }

    assert not {
        case["query"] for case in cases
    } & development_queries

    for case in cases:
        if case["kind"] == "no_answer":
            assert case["expected_doc_ids"] == []
        else:
            assert case["expected_doc_ids"]
            assert set(case["expected_doc_ids"]) <= valid_doc_ids
