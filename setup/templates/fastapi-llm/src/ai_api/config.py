"""Application configuration using Pydantic Settings."""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # API Settings
    api_title: str = "AI API"
    api_version: str = "0.1.0"
    api_debug: bool = False
    
    # Server Settings
    host: str = "0.0.0.0"
    port: int = 8080
    workers: int = 4
    
    # LLM Backend
    llm_backend: Literal["ollama", "vllm", "litellm"] = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:32b"
    
    # vLLM settings (if using vLLM)
    vllm_base_url: str = "http://localhost:8000"
    vllm_model: str = "Qwen/Qwen2.5-32B-Instruct"
    
    # LiteLLM settings (if using LiteLLM)
    litellm_base_url: str = "http://localhost:4000"
    
    # Generation defaults
    default_temperature: float = 0.7
    default_max_tokens: int = 2048
    default_timeout: float = 120.0
    
    # Rate limiting
    rate_limit_requests: int = 100
    rate_limit_period: int = 60  # seconds
    
    # CORS
    cors_origins: list[str] = ["*"]
    
    # Logging
    log_level: str = "INFO"
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


settings = get_settings()
