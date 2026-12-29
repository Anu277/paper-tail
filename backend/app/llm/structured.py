from typing import TypeVar

from groq import GroqError
from pydantic import BaseModel
from langchain_core.runnables import RunnableLambda

from app.llm.client import FALLBACK_EXCEPTIONS, get_fallback_llm, get_llm
from app.performance import current_run_metrics

T = TypeVar("T", bound=BaseModel)


class DailyQuotaExhausted(RuntimeError):
    """A provider's PER-DAY request quota is spent. Deliberately NOT a GroqError:
    with_retry() only retries GroqError, and waiting 15-60s cannot fix a limit
    that resets in minutes-to-hours (observed: 'RPD: Limit 100, Used 100').
    The original provider error is chained as __cause__."""


def _is_daily_quota(error: BaseException) -> bool:
    text = str(error).lower()
    return "429" in text and ("per day" in text or "(rpd)" in text)


def call_structured(prompt: str, schema: type[T]) -> T:
    """Call the LLM constrained to a Pydantic schema.

    Model history worth knowing if this ever breaks again:

    - openai/gpt-oss-120b (previous model) failed the default
      with_structured_output() (method="function_calling") — it wouldn't
      reliably call the forced tool, and Groq rejected that with 'Tool
      choice is required, but model did not call a tool'. Working around
      it meant forcing method="json_mode", which brought its own problems:
      Groq's json_mode requires the literal word "json" in the prompt or
      it 400s, and json_mode only guarantees valid JSON, not the *shape*
      asked for — it doesn't enforce field names or nested structure, so
      we had to hand-dump the full schema.model_json_schema() into the
      prompt text just to get the model to follow it.
    - qwen/qwen3.8-27b (current model) supports real function_calling
      correctly — verified directly — so none of the above applies. Using
      the default method here means the schema goes through the API's
      native tool-definition mechanism instead of being dumped as raw text
      into the prompt. That distinction matters: qwen, given the same
      raw-schema-dump-in-prompt approach gpt-oss-120b needed, got
      confused and echoed the schema definition itself back as if it were
      the answer, rather than an instance of it. Don't reintroduce
      method="json_mode"/the schema dump unless a future model needs it
      the way gpt-oss-120b did — check with a real test first, the way
      this was found, rather than assuming.

    Retry-with-backoff stays regardless of model: a real production run
    hit "413 Request too large... tokens per minute (TPM): Limit 8000"
    from Groq's free tier — a ROLLING rate limit across all recent calls
    within 60s, not a single-request size cap. 11 real calls for one
    research question can exceed that budget even with reasonably-sized
    prompts, since Groq is fast enough to fire them all within the same
    minute window. Groq maps this to the generic APIStatusError (413),
    not the narrower RateLimitError (429 only), so we retry on GroqError
    to catch both. with_retry()'s *default* backoff (initial=1s,
    exp_base=2) only spans ~7-10s total across 4 attempts — nowhere near
    enough to clear a 60s rolling window — so initial=15s is set
    explicitly to give retries a realistic chance of landing after the
    window resets.
    """
    structured_llm = get_llm().with_structured_output(schema)
    fallback = get_fallback_llm()
    if fallback is not None:
        # Second provider takes over for THIS call when the primary can't answer
        # (quota, outage, or it wouldn't emit valid structured output). Happens
        # inside one attempt, so a spent daily quota fails over instantly instead
        # of burning the retry backoff first.
        structured_llm = structured_llm.with_fallbacks(
            [fallback.with_structured_output(schema)],
            exceptions_to_handle=FALLBACK_EXCEPTIONS,
        )
    metrics = current_run_metrics()
    logical_call = metrics.start_llm_call() if metrics else None

    def invoke_once(value: str) -> T:
        if metrics and logical_call:
            metrics.record_llm_attempt(logical_call)
        try:
            return structured_llm.invoke(value)
        except GroqError as error:
            if _is_daily_quota(error):
                raise DailyQuotaExhausted(str(error)) from error
            raise

    llm = RunnableLambda(invoke_once).with_retry(
        retry_if_exception_type=(GroqError,),
        wait_exponential_jitter=True,
        exponential_jitter_params={"initial": 15, "max": 60},
        stop_after_attempt=4,
    )
    try:
        result = llm.invoke(prompt)
    except BaseException as error:
        if metrics and logical_call:
            metrics.finish_llm_call(logical_call, error)
        raise
    if metrics and logical_call:
        metrics.finish_llm_call(logical_call)
    return result
