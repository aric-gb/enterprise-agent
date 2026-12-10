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
from opentelemetry.trace import SpanKind

from app.config import get_settings
from app.observability import (
    agent_span,
    mark_span_status,
    record_token_usage,
)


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
        max_tokens: int | None = None,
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
        if max_tokens is not None:
            request["max_tokens"] = max_tokens

        with agent_span(
            "llm.chat.completion",
            node_name="llm",
            kind=SpanKind.CLIENT,
            input_data={
                "model": self.model,
                "messages": list(messages),
                "tools": [
                    item.get("function", {}).get("name")
                    for item in (tools or [])
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            attributes={
                "gen_ai.operation.name": "chat",
                "gen_ai.request.model": self.model,
            },
        ) as span:
            try:
                response = self._client.chat.completions.create(**request)
            except APITimeoutError as exc:
                error = LLMServiceError("模型请求超时")
                mark_span_status(
                    span,
                    success=False,
                    error=str(error),
                    error_type=type(exc).__name__,
                )
                raise error from exc
            except AuthenticationError as exc:
                error = LLMServiceError("模型 API Key 无效")
                mark_span_status(
                    span,
                    success=False,
                    error=str(error),
                    error_type=type(exc).__name__,
                )
                raise error from exc
            except RateLimitError as exc:
                error = LLMServiceError("模型请求超过限流限制")
                mark_span_status(
                    span,
                    success=False,
                    error=str(error),
                    error_type=type(exc).__name__,
                )
                raise error from exc
            except APIConnectionError as exc:
                error = LLMServiceError("无法连接模型服务")
                mark_span_status(
                    span,
                    success=False,
                    error=str(error),
                    error_type=type(exc).__name__,
                )
                raise error from exc
            except APIStatusError as exc:
                error = LLMServiceError(
                    f"模型服务返回错误状态码：{exc.status_code}"
                )
                mark_span_status(
                    span,
                    success=False,
                    error=str(error),
                    error_type=type(exc).__name__,
                )
                raise error from exc
            except OpenAIError as exc:
                error = LLMServiceError("模型服务调用失败")
                mark_span_status(
                    span,
                    success=False,
                    error=str(error),
                    error_type=type(exc).__name__,
                )
                raise error from exc

            if not response.choices:
                error = LLMServiceError("模型返回了空响应")
                mark_span_status(
                    span,
                    success=False,
                    error=str(error),
                    error_type="EmptyResponse",
                )
                raise error

            message = response.choices[0].message

            if not message.content and not message.tool_calls:
                error = LLMServiceError(
                    "模型响应既没有文本也没有工具调用"
                )
                mark_span_status(
                    span,
                    success=False,
                    error=str(error),
                    error_type="EmptyMessage",
                )
                raise error

            usage = getattr(response, "usage", None)
            input_tokens = int(
                getattr(usage, "prompt_tokens", 0) or 0
            )
            output_tokens = int(
                getattr(usage, "completion_tokens", 0) or 0
            )
            total_tokens = int(
                getattr(usage, "total_tokens", 0) or 0
            )
            record_token_usage(
                span,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
            )
            span.set_attribute(
                "gen_ai.response.model",
                str(getattr(response, "model", "") or self.model),
            )
            finish_reason = getattr(
                response.choices[0],
                "finish_reason",
                None,
            )
            if finish_reason:
                span.set_attribute(
                    "gen_ai.response.finish_reasons",
                    str(finish_reason),
                )

            mark_span_status(
                span,
                success=True,
                output={
                    "content": message.content,
                    "tool_calls": [
                        {
                            "id": getattr(tool_call, "id", ""),
                            "name": getattr(
                                getattr(tool_call, "function", None),
                                "name",
                                "",
                            ),
                            "arguments": getattr(
                                getattr(tool_call, "function", None),
                                "arguments",
                                "",
                            ),
                        }
                        for tool_call in (message.tool_calls or [])
                    ],
                    "finish_reason": finish_reason,
                },
            )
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
