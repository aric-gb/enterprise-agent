from __future__ import annotations

import argparse
import json
import math
import statistics
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.db.session import SessionLocal
from app.llm.embedding_client import get_embedding_client
from app.retrieval import RetrievalMode
from app.services.knowledge_service import (
    get_retrieval_pipeline,
    search_knowledge_with_trace,
)
from evaluation.retrieval_metrics import (
    dedupe_preserving_order,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CASES_PATH = (
    PROJECT_ROOT / "data" / "documents" / "eval" / "retrieval_cases.jsonl"
)
DEFAULT_OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "documents"
    / "eval"
    / "retrieval_hybrid_report.json"
)
DEFAULT_MARKDOWN_PATH = (
    PROJECT_ROOT
    / "data"
    / "documents"
    / "eval"
    / "retrieval_hybrid_report.md"
)
EMBEDDING_BATCH_SIZE = 10
ALL_MODES = tuple(RetrievalMode)
BM25_MODES = {
    RetrievalMode.BM25,
    RetrievalMode.HYBRID,
    RetrievalMode.HYBRID_RERANK,
}


def load_cases(cases_path: Path) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    with cases_path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                case = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"评测文件第 {line_number} 行不是合法 JSON"
                ) from exc

            required = {"case_id", "query", "expected_doc_ids", "kind"}
            missing = required - set(case)
            if missing:
                raise ValueError(
                    f"评测文件第 {line_number} 行缺少字段："
                    f"{', '.join(sorted(missing))}"
                )

            if case["kind"] not in {"answerable", "no_answer"}:
                raise ValueError(
                    f"评测文件第 {line_number} 行的 kind 非法"
                )

            cases.append(case)

    if not cases:
        raise ValueError("检索评测集为空")

    return cases


def precompute_query_vectors(
    queries: Sequence[str],
) -> dict[str, list[float]]:
    unique_queries = list(dict.fromkeys(queries))
    client = get_embedding_client()
    vectors: list[list[float]] = []

    for start in range(0, len(unique_queries), EMBEDDING_BATCH_SIZE):
        vectors.extend(
            client.embed_texts(
                unique_queries[start : start + EMBEDDING_BATCH_SIZE]
            )
        )

    if len(vectors) != len(unique_queries):
        raise RuntimeError("Embedding 返回数量与唯一查询数量不一致")

    return dict(zip(unique_queries, vectors, strict=True))


def evaluate(
    *,
    cases_path: Path,
    modes: Sequence[RetrievalMode],
    k_values: Sequence[int],
    minimum_similarity: float,
    repetitions: int,
    allow_degraded: bool,
) -> dict[str, Any]:
    cases = load_cases(cases_path)
    answerable_cases = [
        case for case in cases if case["kind"] == "answerable"
    ]
    no_answer_cases = [
        case for case in cases if case["kind"] == "no_answer"
    ]
    max_k = max(k_values)
    pipeline = get_retrieval_pipeline()
    needs_embedding = any(mode != RetrievalMode.BM25 for mode in modes)
    vectors = (
        precompute_query_vectors([str(case["query"]) for case in cases])
        if needs_embedding
        else {}
    )

    with SessionLocal() as db:
        if any(mode in BM25_MODES for mode in modes):
            warmed_chunks = pipeline.warm(
                db,
                allowed_access_levels=("internal",),
            )
            print(f"BM25 index warmed with {warmed_chunks} chunks")

        mode_reports: dict[str, Any] = {}
        for mode in modes:
            mode_reports[mode.value] = _evaluate_mode(
                db,
                cases=cases,
                answerable_cases=answerable_cases,
                no_answer_cases=no_answer_cases,
                vectors=vectors,
                mode=mode,
                k_values=k_values,
                max_k=max_k,
                minimum_similarity=minimum_similarity,
                repetitions=repetitions,
                pipeline=pipeline,
            )

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset": {
            "path": str(cases_path.resolve().relative_to(PROJECT_ROOT)),
            "case_count": len(cases),
            "answerable_count": len(answerable_cases),
            "no_answer_count": len(no_answer_cases),
            "relevance_unit": "doc_id",
        },
        "protocol": {
            "modes": [mode.value for mode in modes],
            "k_values": list(k_values),
            "minimum_similarity": minimum_similarity,
            "repetitions": repetitions,
            "query_embeddings": "precomputed once and shared by all modes",
            "document_deduplication": True,
        },
        "modes": mode_reports,
    }
    report["markdown"] = render_markdown(report)

    if not allow_degraded:
        for mode in modes:
            mode_report = mode_reports[mode.value]
            if mode_report["degraded_count"] > 0:
                raise RuntimeError(
                    f"{mode.value} 有 {mode_report['degraded_count']} 次请求"
                    "发生降级；使用 --allow-degraded 记录降级结果"
                )

    return report


def _evaluate_mode(
    db,
    *,
    cases: Sequence[dict[str, Any]],
    answerable_cases: Sequence[dict[str, Any]],
    no_answer_cases: Sequence[dict[str, Any]],
    vectors: dict[str, list[float]],
    mode: RetrievalMode,
    k_values: Sequence[int],
    max_k: int,
    minimum_similarity: float,
    repetitions: int,
    pipeline,
) -> dict[str, Any]:
    case_results: list[dict[str, Any]] = []
    total_latencies: list[float] = []
    stage_samples: dict[str, list[float]] = {
        "embedding": [],
        "dense": [],
        "bm25": [],
        "fusion": [],
        "rerank": [],
        "total": [],
    }
    degraded_count = 0
    rerank_applied_count = 0

    for case in cases:
        query = str(case["query"])
        query_results = []

        for _ in range(repetitions):
            result = search_knowledge_with_trace(
                db,
                query,
                top_k=max_k,
                minimum_similarity=minimum_similarity,
                allowed_access_levels=("internal",),
                retrieval_mode=mode,
                query_vector=vectors.get(query),
                pipeline=pipeline,
            )
            query_results.append(result)

        result = query_results[-1]
        timings = result.timings.as_dict()
        latency_values = [
            item.timings.total_ms for item in query_results
        ]
        total_latencies.extend(latency_values)
        for stage in stage_samples:
            stage_samples[stage].extend(
                item.timings.as_dict()[stage] for item in query_results
            )

        degraded_count += sum(item.degraded for item in query_results)
        rerank_applied_count += sum(
            item.rerank_applied for item in query_results
        )
        ranked_doc_ids = dedupe_preserving_order(
            hit.doc_id for hit in result.hits
        )
        expected_doc_ids = list(case["expected_doc_ids"])

        case_result = {
            "case_id": case["case_id"],
            "query": query,
            "kind": case["kind"],
            "expected_doc_ids": expected_doc_ids,
            "actual_doc_ids": ranked_doc_ids,
            "chunk_ids": [hit.chunk_id for hit in result.hits],
            "scores": [
                {
                    "chunk_id": hit.chunk_id,
                    "doc_id": hit.doc_id,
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
                }
                for hit in result.hits
            ],
            "timings_ms": timings,
            "candidate_counts": dict(result.candidate_counts),
            "rerank_applied": result.rerank_applied,
            "degraded": result.degraded,
            "error": result.error,
        }

        if case["kind"] == "answerable":
            for k in k_values:
                case_result[f"recall_at_{k}"] = round(
                    recall_at_k(expected_doc_ids, ranked_doc_ids, k),
                    4,
                )
                case_result[f"ndcg_at_{k}"] = round(
                    ndcg_at_k(expected_doc_ids, ranked_doc_ids, k),
                    4,
                )
            case_result["mrr"] = round(
                reciprocal_rank(
                    expected_doc_ids,
                    ranked_doc_ids,
                    k=max_k,
                ),
                4,
            )
        else:
            case_result["empty_result"] = not ranked_doc_ids

        case_results.append(case_result)

    answerable_results = [
        result
        for result in case_results
        if result["kind"] == "answerable"
    ]
    no_answer_results = [
        result
        for result in case_results
        if result["kind"] == "no_answer"
    ]
    metrics: dict[str, float] = {}

    for k in k_values:
        metrics[f"recall_at_{k}"] = round(
            _mean(
                result[f"recall_at_{k}"]
                for result in answerable_results
            ),
            4,
        )
        metrics[f"ndcg_at_{k}"] = round(
            _mean(
                result[f"ndcg_at_{k}"]
                for result in answerable_results
            ),
            4,
        )

    metrics["mrr"] = round(
        _mean(result["mrr"] for result in answerable_results),
        4,
    )
    metrics["no_answer_refusal_accuracy"] = round(
        _mean(result["empty_result"] for result in no_answer_results),
        4,
    )

    return {
        "metrics": metrics,
        "latency_ms": {
            "count": len(total_latencies),
            "mean": round(statistics.fmean(total_latencies), 3),
            "median": round(statistics.median(total_latencies), 3),
            "p95": round(_percentile(total_latencies, 0.95), 3),
            "stage_mean": {
                stage: round(statistics.fmean(values), 3)
                for stage, values in stage_samples.items()
            },
        },
        "degraded_count": degraded_count,
        "rerank_applied_count": rerank_applied_count,
        "results": case_results,
    }


def render_markdown(report: dict[str, Any]) -> str:
    k_values = report["protocol"]["k_values"]
    columns = ["模式"]

    for k in k_values:
        columns.extend([f"Recall@{k}", f"NDCG@{k}"])

    columns.extend(["MRR", "无答案拒答", "平均耗时 ms", "P95 耗时 ms"])
    lines = [
        "# RAG 混合检索评测",
        "",
        f"生成时间：`{report['generated_at']}`",
        "",
        (
            f"数据集：{report['dataset']['case_count']} 条"
            f"（可回答 {report['dataset']['answerable_count']}，"
            f"无答案 {report['dataset']['no_answer_count']}）"
        ),
        "",
        "| " + " | ".join(columns) + " |",
        "|" + "|".join("---" for _ in columns) + "|",
    ]

    for mode, result in report["modes"].items():
        values = [f"`{mode}`"]
        for k in k_values:
            values.append(f"{result['metrics'][f'recall_at_{k}']:.4f}")
            values.append(f"{result['metrics'][f'ndcg_at_{k}']:.4f}")
        values.extend(
            [
                f"{result['metrics']['mrr']:.4f}",
                (
                    f"{result['metrics']['no_answer_refusal_accuracy']:.4f}"
                ),
                f"{result['latency_ms']['mean']:.3f}",
                f"{result['latency_ms']['p95']:.3f}",
            ]
        )
        lines.append("| " + " | ".join(values) + " |")

    lines.extend(
        [
            "",
            "指标按文档 ID 去重后计算，相关标签为二值标签。",
            "查询向量在计时前批量预计算，四种模式共享同一批向量。",
        ]
    )
    return "\n".join(lines) + "\n"


def write_report(
    report: dict[str, Any],
    *,
    output_path: Path,
    markdown_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(report["markdown"], encoding="utf-8")


def parse_modes(value: str) -> list[RetrievalMode]:
    modes: list[RetrievalMode] = []

    for raw_mode in value.split(","):
        mode = raw_mode.strip()
        if not mode:
            continue
        try:
            parsed = RetrievalMode(mode)
        except ValueError as exc:
            supported = ", ".join(item.value for item in ALL_MODES)
            raise argparse.ArgumentTypeError(
                f"不支持的评测模式 {mode!r}，可选：{supported}"
            ) from exc
        if parsed not in modes:
            modes.append(parsed)

    if not modes:
        raise argparse.ArgumentTypeError("至少需要一个评测模式")

    return modes


def parse_k_values(value: str) -> list[int]:
    values: list[int] = []
    for raw_value in value.split(","):
        try:
            parsed = int(raw_value.strip())
        except ValueError as exc:
            raise argparse.ArgumentTypeError("K 必须是整数") from exc
        if not 1 <= parsed <= 20:
            raise argparse.ArgumentTypeError("K 必须在 1 到 20 之间")
        if parsed not in values:
            values.append(parsed)

    if not values:
        raise argparse.ArgumentTypeError("至少需要一个 K")

    return sorted(values)


def _mean(values) -> float:
    materialized = list(values)
    return statistics.fmean(materialized) if materialized else 0.0


def _percentile(values: Sequence[float], ratio: float) -> float:
    if not values:
        return 0.0

    ordered = sorted(values)
    index = max(0, math.ceil(len(ordered) * ratio) - 1)
    return ordered[index]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Dense, BM25, Hybrid and Hybrid+Reranker on the same "
            "retrieval dataset."
        )
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=CASES_PATH,
        help="JSONL retrieval dataset; defaults to the development set.",
    )
    parser.add_argument(
        "--modes",
        type=parse_modes,
        default=list(ALL_MODES),
        help="Comma-separated modes; default evaluates all four.",
    )
    parser.add_argument(
        "--k-values",
        type=parse_k_values,
        default=[3, 5],
        help="Comma-separated K values, for example 3,5.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Legacy alias that evaluates one K value.",
    )
    parser.add_argument(
        "--minimum-similarity",
        type=float,
        default=0.50,
        help="Dense candidate similarity floor.",
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=1,
        help="Retrieve each query this many times for latency statistics.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
    )
    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=DEFAULT_MARKDOWN_PATH,
    )
    parser.add_argument(
        "--allow-degraded",
        action="store_true",
        help="Write results even when the reranker falls back to RRF.",
    )
    args = parser.parse_args()

    k_values = [args.top_k] if args.top_k is not None else args.k_values
    if any(k < 1 or k > 20 for k in k_values):
        parser.error("--top-k 必须在 1 到 20 之间")
    if args.repetitions < 1:
        parser.error("--repetitions 必须大于等于 1")

    report = evaluate(
        cases_path=args.cases,
        modes=args.modes,
        k_values=k_values,
        minimum_similarity=args.minimum_similarity,
        repetitions=args.repetitions,
        allow_degraded=args.allow_degraded,
    )
    write_report(
        report,
        output_path=args.output,
        markdown_path=args.markdown_output,
    )
    print(report["markdown"])
    print(f"JSON report: {args.output}")
    print(f"Markdown report: {args.markdown_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
