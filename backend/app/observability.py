"""traceroot tracing setup. Called once, as early as possible, from every real
entry point (the FastAPI app and the eval harness), not just app.main, since
eval runs are exactly the kind of run worth tracing too.

traceroot's LangChain integration instruments LangChain/LangGraph through
OpenTelemetry callbacks, so every graph node and every LLM call (Groq or the
Gemini fallback) becomes a span in one trace — no per-node code needed. The
graph's run_name becomes the trace's root span name ("chat: ..." / "eval: ...").

No-op (zero behavior/latency change) when traceroot_api_key is unset —
safe to call unconditionally.
"""

import functools
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from typing import Any, TypeVar

from app.config.settings import get_settings

_enabled = False

F = TypeVar("F", bound=Callable[..., Any])


def setup_tracing() -> None:
    global _enabled
    settings = get_settings()
    if not settings.traceroot_api_key:
        return
    # Imported lazily so an untraced run never loads the OpenTelemetry stack.
    import traceroot
    from traceroot import Integration

    traceroot.initialize(
        api_key=settings.traceroot_api_key,
        host_url=settings.traceroot_host_url or None,
        integrations=[Integration.LANGCHAIN],
    )
    _enabled = True


def trace_tags(*tags: str) -> AbstractContextManager[object]:
    """Tag every span started inside the block (e.g. "chat" vs "eval").

    LangChain's own config["tags"] is not exported by the OpenTelemetry
    instrumentation, so tags go through OpenInference's context instead.
    """
    if not _enabled:
        return nullcontext()
    from traceroot import using_attributes

    return using_attributes(tags=list(tags))


def traced(name: str, *, capture_output: bool = True) -> Callable[[F], F]:
    """Record each call of the decorated function as its own span in the trace,
    nested under the graph step that made it — so non-LLM work (embedding,
    index loads, keyword search) shows its latency next to the LLM calls.

    A plain call when tracing is off. capture_output=False for return values
    that are big or not JSON (a loaded index), which would bloat the span.
    """

    def decorate(func: F) -> F:
        traced_func: Callable[..., Any] | None = None

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            nonlocal traced_func
            if not _enabled:
                return func(*args, **kwargs)
            if traced_func is None:
                from traceroot import observe

                traced_func = observe(name=name, capture_output=capture_output)(func)
            return traced_func(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorate
