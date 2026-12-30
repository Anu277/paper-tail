from functools import lru_cache
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env")

    # Which provider answers by default. The OTHER provider (if its key is set)
    # becomes an automatic fallback when the primary errors or runs out of quota.
    # Gemini by default: Groq's free tier allows only ~1000 output tokens/minute,
    # and one research question generates ~3000, so a Groq-first run spends
    # minutes waiting on rate limits.
    llm_provider: Literal["groq", "gemini"] = "gemini"

    groq_api_key: str = ""
    groq_model: str = "qwen/qwen3.8-27b"

    # Google AI Studio key (free tier exists — https://aistudio.google.com/apikey).
    # GEMINI_MODEL must be a model your key can actually use: list them with
    #   uv run python -m scripts.list_gemini_models
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    # How long Gemini may think before answering. Gemini 3 models think by
    # default and decide per call how long; on PaperTail's planner/decide steps
    # that measured 7-11s vs ~1s at "minimal", with identical answers on a
    # 10-case quality test (prompt injections, trap claims, contradictions).
    # "default" sends nothing and lets the model decide.
    gemini_reasoning_effort: Literal["minimal", "low", "medium", "high", "default"] = (
        "minimal"
    )
    openalex_email: str = ""
    openalex_api_key: str = ""

    # traceroot tracing — optional. Blank key = tracing off, zero behavior
    # change. The key is per traceroot project (create one in the project's
    # settings at app.traceroot.ai). Host URL blank = traceroot cloud; set it
    # only for a self-hosted traceroot.
    traceroot_api_key: str = ""
    traceroot_host_url: str = ""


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
