from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


# class Settings(BaseSettings):
#     database_url: str

#     dashscope_api_key: SecretStr = SecretStr("")
#     llm_base_url: str = ""
#     llm_model: str = ""

#     model_config = SettingsConfigDict(
#         env_file=BASE_DIR / ".env",
#         env_file_encoding="utf-8",
#         extra="ignore",
#     )


class Settings(BaseSettings):
    database_url: str

    dashscope_api_key: SecretStr = SecretStr("")
    llm_base_url: str = ""
    llm_model: str = ""

    llm_request_timeout_seconds: float = 30.0
    llm_max_retries: int = 2
    llm_context_window_tokens: int = 32_768
    llm_output_reserve_tokens: int = 2_048
    llm_context_safety_tokens: int = 1_024

    # 向量模型配置
    embedding_api_key: SecretStr = SecretStr("")
    embedding_base_url: str = ""
    embedding_model: str = ""
    embedding_dimensions: int = 1024
    embedding_timeout_seconds: float = 30.0
    embedding_max_retries: int = 2

    # RAG 检索模式与融合参数
    rag_retrieval_mode: Literal[
        "dense",
        "bm25",
        "hybrid",
        "hybrid_rerank",
    ] = "hybrid_rerank"
    rag_candidate_k: int = Field(default=20, ge=1, le=100)
    rag_rrf_k: int = Field(default=60, ge=1)
    rag_rerank_candidate_k: int = Field(default=10, ge=1, le=100)
    rag_min_reranker_score: float = Field(default=0.10, ge=0.0, le=1.0)
    rag_rerank_fail_open: bool = True
    rag_bm25_title_weight: int = Field(default=2, ge=1, le=5)
    rag_bm25_cache_size: int = Field(default=8, ge=1, le=32)

    # DashScope gte-rerank-v2
    rag_reranker_api_key: SecretStr = SecretStr("")
    rag_reranker_endpoint: str = (
        "https://dashscope.aliyuncs.com/api/v1/services/"
        "rerank/text-rerank/text-rerank"
    )
    rag_reranker_model: str = "gte-rerank-v2"
    rag_reranker_timeout_seconds: float = Field(default=30.0, gt=0.0)
    rag_reranker_max_retries: int = Field(default=1, ge=0)

    # 身份认证：关闭时保留旧版开发兼容；生产环境必须开启。
    auth_enabled: bool = False
    auth_dev_token_enabled: bool = False
    auth_jwt_secret: SecretStr = SecretStr("")
    auth_jwt_issuer: str = "enterprise-agent-dev"
    auth_jwt_audience: str = "enterprise-agent-api"
    auth_jwks_url: str = ""
    auth_employee_id_claim: str = "employee_id"
    auth_email_claim: str = "email"
    auth_leeway_seconds: int = Field(default=30, ge=0, le=300)
    auth_dev_token_ttl_seconds: int = Field(
        default=3_600,
        ge=60,
        le=86_400,
    )

    # API 限流：按认证员工限流，未认证时退化为按客户端地址限流。
    rate_limit_enabled: bool = True
    rate_limit_chat_per_minute: int = Field(default=120, ge=1)
    rate_limit_task_per_minute: int = Field(default=20, ge=1)

    # 工具执行软超时。超时后 API 停止等待，但无法强制终止已进入的线程。
    tool_timeout_seconds: float = Field(default=20.0, gt=0.0)
    tool_timeout_max_workers: int = Field(default=8, ge=1, le=64)

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
