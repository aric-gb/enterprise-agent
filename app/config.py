from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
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

    # 向量模型配置
    embedding_api_key: SecretStr = SecretStr("")
    embedding_base_url: str = ""
    embedding_model: str = ""
    embedding_dimensions: int = 1024
    embedding_timeout_seconds: float = 30.0
    embedding_max_retries: int = 2

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
