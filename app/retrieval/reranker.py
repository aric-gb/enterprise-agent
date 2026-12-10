from __future__ import annotations

import math
import time
from dataclasses import replace
from typing import Protocol, Sequence

import httpx

from app.retrieval.models import KnowledgeHit, RetrievalError


class Reranker(Protocol):
    def rerank(
        self,
        query: str,
        hits: Sequence[KnowledgeHit],
        *,
        top_k: int,
    ) -> list[KnowledgeHit]: ...


class RerankerError(RetrievalError):
    """Reranker 请求或响应解析失败。"""


class DashScopeReranker:
    def __init__(
        self,
        *,
        api_key: str,
        endpoint: str,
        model: str,
        timeout_seconds: float = 30.0,
        max_retries: int = 1,
    ) -> None:
        if not api_key.strip():
            raise RerankerError(
                "Reranker 未配置 API Key，请设置 RAG_RERANKER_API_KEY "
                "或 DASHSCOPE_API_KEY"
            )

        if not endpoint.strip():
            raise RerankerError("Reranker endpoint 不能为空")

        if not model.strip():
            raise RerankerError("Reranker 模型不能为空")

        if timeout_seconds <= 0:
            raise RerankerError("Reranker 超时时间必须大于 0")

        if max_retries < 0:
            raise RerankerError("Reranker 最大重试次数不能小于 0")

        self.api_key = api_key
        self.endpoint = endpoint
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

    def rerank(
        self,
        query: str,
        hits: Sequence[KnowledgeHit],
        *,
        top_k: int,
    ) -> list[KnowledgeHit]:
        if not hits:
            return []

        if top_k < 1:
            raise RerankerError("Reranker top_k 必须大于 0")

        documents = [
            (
                f"标题：{hit.title}\n"
                f"章节：{hit.section_path}\n"
                f"正文：{hit.content}"
            )
            for hit in hits
        ]
        payload = {
            "model": self.model,
            "input": {
                "query": query,
                "documents": documents,
            },
            "parameters": {
                "return_documents": False,
                "top_n": min(top_k, len(hits)),
            },
        }

        data = self._post_with_retry(payload)
        results = data.get("output", {}).get("results")
        if not isinstance(results, list):
            raise RerankerError("Reranker 响应缺少 output.results")

        reranked: list[KnowledgeHit] = []
        seen_indices: set[int] = set()

        for item in results:
            if not isinstance(item, dict):
                raise RerankerError("Reranker 结果项格式非法")

            try:
                index = int(item["index"])
                score = float(item["relevance_score"])
            except (KeyError, TypeError, ValueError) as exc:
                raise RerankerError("Reranker 结果缺少 index 或 relevance_score") from exc

            if not 0 <= index < len(hits):
                raise RerankerError(f"Reranker 返回越界索引：{index}")

            if index in seen_indices or not math.isfinite(score):
                continue

            seen_indices.add(index)
            normalized_score = min(1.0, max(0.0, score))
            hit = hits[index]
            reranked.append(
                replace(
                    hit,
                    similarity=normalized_score,
                    rerank_score=normalized_score,
                    retrieval_sources=tuple(
                        dict.fromkeys((*hit.retrieval_sources, "reranker"))
                    ),
                )
            )

        reranked.sort(
            key=lambda hit: (
                -(hit.rerank_score or 0.0),
                hit.chunk_id,
            )
        )
        return reranked

    def _post_with_retry(self, payload: dict[str, object]) -> dict[str, object]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                response = httpx.post(
                    self.endpoint,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout_seconds,
                )
                response.raise_for_status()
                data = response.json()
                if not isinstance(data, dict):
                    raise RerankerError("Reranker 响应不是 JSON 对象")
                return data
            except httpx.HTTPStatusError as exc:
                last_error = exc
                if exc.response.status_code < 500:
                    break
            except (
                httpx.HTTPError,
                ValueError,
                RerankerError,
            ) as exc:
                last_error = exc

            if attempt < self.max_retries:
                time.sleep(0.25 * (2**attempt))

        raise RerankerError(f"Reranker 调用失败：{last_error}") from last_error
