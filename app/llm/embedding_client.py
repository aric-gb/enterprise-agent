from __future__ import annotations

from functools import lru_cache
from typing import Sequence

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    OpenAI,
    OpenAIError,
    RateLimitError,
)

from app.config import get_settings


class EmbeddingConfigurationError(RuntimeError):
    """Embedding 模型配置缺失。"""


class EmbeddingServiceError(RuntimeError):
    """Embedding 服务调用失败。"""


class EmbeddingClient:
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        dimensions: int,
        timeout_seconds: float,
        max_retries: int,
    ) -> None:
        self.model = model
        self.dimensions = dimensions
        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_seconds,
            max_retries=max_retries,
        )

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        cleaned_texts = [text.strip() for text in texts]

        if not cleaned_texts:
            raise ValueError("Embedding 输入不能为空")

        if any(not text for text in cleaned_texts):
            raise ValueError("Embedding 输入不能包含空字符串")

        try:
            response = self._client.embeddings.create(
                model=self.model,
                input=cleaned_texts,
            )
        except APITimeoutError as exc:
            raise EmbeddingServiceError("Embedding 请求超时") from exc
        except AuthenticationError as exc:
            raise EmbeddingServiceError("Embedding API Key 无效") from exc
        except RateLimitError as exc:
            raise EmbeddingServiceError("Embedding 请求超过限流限制") from exc
        except APIConnectionError as exc:
            raise EmbeddingServiceError("无法连接 Embedding 服务") from exc
        except APIStatusError as exc:
            raise EmbeddingServiceError(
                f"Embedding 服务返回错误状态码：{exc.status_code}"
            ) from exc
        except OpenAIError as exc:
            raise EmbeddingServiceError("Embedding 服务调用失败") from exc

        ordered_items = sorted(
            response.data,
            key=lambda item: item.index,
        )

        if len(ordered_items) != len(cleaned_texts):
            raise EmbeddingServiceError("Embedding 返回数量与输入数量不一致")

        vectors = [list(item.embedding) for item in ordered_items]

        invalid_dimensions = [
            len(vector) for vector in vectors if len(vector) != self.dimensions
        ]

        if invalid_dimensions:
            raise EmbeddingServiceError(
                f"Embedding 维度不符合预期：期望 {self.dimensions}，"
                f"实际 {invalid_dimensions}"
            )

        return vectors


@lru_cache(maxsize=1)
def get_embedding_client() -> EmbeddingClient:
    settings = get_settings()
    api_key = settings.embedding_api_key.get_secret_value()

    if not api_key or api_key in {
        "your_api_key",
        "replace_me",
        "placeholder",
    }:
        raise EmbeddingConfigurationError("请在 .env 中配置有效的 EMBEDDING_API_KEY")

    if not settings.embedding_base_url:
        raise EmbeddingConfigurationError("请在 .env 中配置 EMBEDDING_BASE_URL")

    if not settings.embedding_model:
        raise EmbeddingConfigurationError("请在 .env 中配置 EMBEDDING_MODEL")

    if settings.embedding_dimensions <= 0:
        raise EmbeddingConfigurationError("EMBEDDING_DIMENSIONS 必须大于 0")

    if settings.embedding_timeout_seconds <= 0:
        raise EmbeddingConfigurationError("EMBEDDING_TIMEOUT_SECONDS 必须大于 0")

    if settings.embedding_max_retries < 0:
        raise EmbeddingConfigurationError("EMBEDDING_MAX_RETRIES 不能小于 0")

    return EmbeddingClient(
        api_key=api_key,
        base_url=settings.embedding_base_url,
        model=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
        timeout_seconds=settings.embedding_timeout_seconds,
        max_retries=settings.embedding_max_retries,
    )
