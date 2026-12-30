from collections.abc import Iterator
from functools import lru_cache
from typing import TypedDict

from google.genai.errors import APIError as GeminiAPIError
from groq import GroqError
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai.chat_models import GoogleGenerativeAIError
from langchain_groq import ChatGroq

from app.config.settings import get_settings

# Failures that mean "this provider can't answer right now" — quota, outage, a model
# that wouldn't produce the structured output. NOT programming errors (those must
# stay loud), so this is deliberately not just `Exception`.
# langchain-google-genai re-raises most Gemini SDK errors as its own
# GoogleGenerativeAIError subclasses (GoogleRateLimitError for a 429, ...), which
# are NOT google.genai APIError subclasses, so both bases are needed.
FALLBACK_EXCEPTIONS: tuple[type[BaseException], ...] = (
    GroqError,
    OutputParserException,
    GeminiAPIError,
    GoogleGenerativeAIError,
)


def _retry_kwargs(max_retries: int | None) -> dict:
    return {} if max_retries is None else {"max_retries": max_retries}


def _build_gemini(max_retries: int | None = None) -> BaseChatModel:
    from langchain_google_genai import ChatGoogleGenerativeAI

    settings = get_settings()
    effort = settings.gemini_reasoning_effort
    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.gemini_api_key,
        temperature=0,
        max_output_tokens=4096,
        **({} if effort == "default" else {"reasoning_effort": effort}),
        **_retry_kwargs(max_retries),
    )


def _build_groq(max_retries: int | None = None) -> ChatGroq:
    settings = get_settings()
    return ChatGroq(
        api_key=settings.groq_api_key,
        model=settings.groq_model,
        temperature=0,
        # max_tokens defaults to None here, meaning Groq's own silent
        # server-side default applies — that's what truncated a real
        # final_report mid-sentence (with a stray non-English token
        # leaking in right at the cutoff point) with no error raised.
        # Set explicitly so longer outputs like the report aren't capped.
        max_tokens=4096,
        **_retry_kwargs(max_retries),
    )


def _has_fallback() -> bool:
    settings = get_settings()
    other_key = (
        settings.groq_api_key
        if settings.llm_provider == "gemini"
        else settings.gemini_api_key
    )
    return bool(other_key)


@lru_cache
def get_llm() -> BaseChatModel:
    """The primary model, per LLM_PROVIDER.

    With a fallback configured, the primary makes ONE attempt: its SDK's own
    retries (Gemini 6, Groq 2) sleep through rate-limit windows inside a single
    call (a 34s planner step was measured in a trace) before the fallback ever
    gets a chance. Without a fallback, the SDK defaults are kept.
    """
    retries = 0 if _has_fallback() else None
    if get_settings().llm_provider == "gemini":
        return _build_gemini(retries)
    return _build_groq(retries)


@lru_cache
def get_fallback_llm() -> BaseChatModel | None:
    """The other provider, if (and only if) its key is configured. None otherwise,
    so behaviour is unchanged for anyone running with a single key."""
    settings = get_settings()
    if settings.llm_provider == "groq":
        return _build_gemini() if settings.gemini_api_key else None
    return _build_groq() if settings.groq_api_key else None


class StreamEvent(TypedDict):
    type: str  # "thinking" | "answer"
    text: str


def stream_llm(prompt: str) -> Iterator[StreamEvent]:
    """Yields reasoning and answer tokens as they arrive, tagged by type.

    For real-time output to the frontend's "processing / background
    thoughts" section (a saved requirement, not built yet) — the eventual
    Answer Generator (stage 10) should use this, since its output is
    free-form text worth showing live. NOT for planner/evaluator/decision
    nodes — those need call_structured()'s validated Pydantic output before
    any of their fields can be used, so there's nothing meaningful to
    stream until the full JSON is already complete.

    gpt-oss-120b streams its chain-of-thought separately from its answer,
    in chunk.additional_kwargs['reasoning_content'] rather than
    chunk.content — confirmed by inspecting real stream chunks, this
    isn't documented anywhere obvious.
    """
    llm = get_llm()
    for chunk in llm.stream(prompt):
        reasoning = chunk.additional_kwargs.get("reasoning_content")
        if reasoning:
            yield {"type": "thinking", "text": reasoning}
        if chunk.content:
            yield {"type": "answer", "text": chunk.content}
