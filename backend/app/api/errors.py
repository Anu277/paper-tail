"""Turns provider/agent exceptions into short, safe messages for the browser.

Why: the SSE error event used to be str(exception). For a Groq 429 that put the
account's organization id, service tier and billing URL on screen; for a failed
structured call it put the model's raw output in the error text (one real run
streamed "You are ChatGPT, a large language model trained by OpenAI..." to the
client). The full detail is logged server-side instead.

Matching is by message text, not exception class, so it works the same for Groq,
Gemini and anything else without importing their client libraries here.
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

_WAIT = re.compile(r"try again in\s+([0-9hms.]+)", re.IGNORECASE)


def friendly_error(error: BaseException) -> str:
    logger.warning("agent error (%s): %s", type(error).__name__, error)
    text = str(error)
    low = text.lower()

    rate_limited = (
        "429" in low or "rate limit" in low or "rate_limit" in low
        or "resource_exhausted" in low or "quota" in low
    )
    if rate_limited:
        wait = _WAIT.search(text)
        when = f" Try again in about {wait.group(1).rstrip('.')}." if wait else " Try again in a few minutes."
        if "per day" in low or "(rpd)" in low or "daily" in low or "quota" in low:
            return "The AI provider's daily request limit has been reached." + when
        return "The AI provider is rate-limiting requests right now." + when
    if "permission_denied" in low or "403" in low or "401" in low or "invalid api key" in low:
        return "The AI provider rejected the API key or its permissions. Check the key in the server's .env file."
    if "413" in low or "request too large" in low or "too large" in low:
        return "That request was too large for the model. Try a shorter question."
    if "tool_use_failed" in low or "did not call a tool" in low or "validation" in low:
        return "The model returned a malformed response. Please try again."
    if "timeout" in low or "timed out" in low or "connection" in low:
        return "Couldn't reach the AI provider. Please try again."
    return "Something went wrong while researching. Please try again."
