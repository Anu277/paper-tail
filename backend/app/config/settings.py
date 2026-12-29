from functools import lru_cache
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env")

    # Which provider answers by default. The OTHER provider (if its key is set)
    # becomes an automatic fallback when the primary errors or runs out of quota.
    llm_provider: Literal["groq", "gemini"] = "groq"

    groq_api_key: str = ""
    groq_model: str = "qwen/qwen3.8-27b"

    # Google AI Studio key (free tier exists — https://aistudio.google.com/apikey).
    # GEMINI_MODEL must be a model your key can actually use: list them with
    #   uv run python -m scripts.list_gemini_models
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    openalex_email: str = ""
    openalex_api_key: str = ""

    # LangSmith tracing — optional. Blank key = tracing off, zero behavior
    # change (LangChain/LangGraph check LANGSMITH_TRACING before doing any
    # work, so this costs nothing when unset). Free tier at smith.langchain.com.
    langsmith_api_key: str = ""
    langsmith_project: str = "paper-tail"


    @model_validator(mode="after")
    def _primary_provider_needs_its_key(self) -> "Settings":
        key = self.groq_api_key if self.llm_provider == "groq" else self.gemini_api_key
        if not key:
            name = "GROQ_API_KEY" if self.llm_provider == "groq" else "GEMINI_API_KEY"
            raise ValueError(f"LLM_PROVIDER={self.llm_provider} but {name} is not set")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
