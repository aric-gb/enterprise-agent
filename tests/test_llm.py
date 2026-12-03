from types import SimpleNamespace

import httpx
import pytest
from openai import APITimeoutError
from pydantic import SecretStr

from app.config import Settings
from app.llm.client import (
    LLMClient,
    LLMConfigurationError,
    LLMServiceError,
    get_llm_client,
)


def build_client() -> LLMClient:
    return LLMClient(
        api_key="test-key",
        base_url="https://example.com/v1",
        model="test-model",
        timeout_seconds=5,
        max_retries=0,
    )


def test_normal_text_response() -> None:
    client = build_client()
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="这是模型返回的中文回复",
                    tool_calls=None,
                )
            )
        ]
    )

    client._client.chat.completions.create = lambda **kwargs: response

    result = client.complete([{"role": "user", "content": "你好"}])

    assert result.choices[0].message.content == "这是模型返回的中文回复"


def test_timeout_becomes_service_error() -> None:
    client = build_client()

    def raise_timeout(**kwargs):
        request = httpx.Request("POST", "https://example.com/v1")
        raise APITimeoutError(request=request)

    client._client.chat.completions.create = raise_timeout

    with pytest.raises(LLMServiceError, match="超时"):
        client.complete([{"role": "user", "content": "你好"}])


def test_empty_response_is_rejected() -> None:
    client = build_client()
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=None,
                    tool_calls=None,
                )
            )
        ]
    )

    client._client.chat.completions.create = lambda **kwargs: response

    with pytest.raises(LLMServiceError, match="没有文本"):
        client.complete([{"role": "user", "content": "你好"}])


def test_placeholder_key_is_rejected(monkeypatch) -> None:
    test_settings = Settings(
        database_url="postgresql+psycopg://test:test@localhost/test",
        dashscope_api_key=SecretStr("your_api_key"),
        llm_base_url="https://example.com/v1",
        llm_model="test-model",
    )

    monkeypatch.setattr(
        "app.llm.client.get_settings",
        lambda: test_settings,
    )
    get_llm_client.cache_clear()

    with pytest.raises(LLMConfigurationError, match="API_KEY"):
        get_llm_client()

    get_llm_client.cache_clear()
