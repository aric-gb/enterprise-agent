from __future__ import annotations

from functools import lru_cache
from typing import Any, Mapping, Sequence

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


class LLMConfigurationError(RuntimeError):
    """模型客户端配置缺失。"""


class LLMServiceError(RuntimeError):
    """模型调用失败或返回结果不可用。"""


class LLMClient:
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        timeout_seconds: float,
        max_retries: int,
    ) -> None:
        self.model = model
        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_seconds,
            max_retries=max_retries,
        )

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.1,
    ):
        """请求模型，返回包含文本或 Tool Call 的原始响应。"""

        request: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "temperature": temperature,
        }

        if tools:
            request["tools"] = tools
            request["tool_choice"] = "auto"

        try:
            response = self._client.chat.completions.create(**request)
        except APITimeoutError as exc:
            raise LLMServiceError("模型请求超时") from exc
        except AuthenticationError as exc:
            raise LLMServiceError("模型 API Key 无效") from exc
        except RateLimitError as exc:
            raise LLMServiceError("模型请求超过限流限制") from exc
        except APIConnectionError as exc:
            raise LLMServiceError("无法连接模型服务") from exc
        except APIStatusError as exc:
            raise LLMServiceError(f"模型服务返回错误状态码：{exc.status_code}") from exc
        except OpenAIError as exc:
            raise LLMServiceError("模型服务调用失败") from exc

        if not response.choices:
            raise LLMServiceError("模型返回了空响应")

        message = response.choices[0].message

        if not message.content and not message.tool_calls:
            raise LLMServiceError("模型响应既没有文本也没有工具调用")

        return response


@lru_cache(maxsize=1)
def get_llm_client() -> LLMClient:
    settings = get_settings()
    api_key = settings.dashscope_api_key.get_secret_value()

    if not api_key or api_key in {
        "your_api_key",
        "replace_me",
        "placeholder",
    }:
        raise LLMConfigurationError("请在 .env 中配置有效的 DASHSCOPE_API_KEY")

    if not settings.llm_base_url:
        raise LLMConfigurationError("请在 .env 中配置 LLM_BASE_URL")

    if not settings.llm_model:
        raise LLMConfigurationError("请在 .env 中配置 LLM_MODEL")

    if settings.llm_request_timeout_seconds <= 0:
        raise LLMConfigurationError("LLM_REQUEST_TIMEOUT_SECONDS 必须大于 0")

    if settings.llm_max_retries < 0:
        raise LLMConfigurationError("LLM_MAX_RETRIES 不能小于 0")

    return LLMClient(
        api_key=api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        timeout_seconds=settings.llm_request_timeout_seconds,
        max_retries=settings.llm_max_retries,
    )
