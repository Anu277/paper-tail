"""Offline tests (no network, no LLM): friendly errors, provider config, quota handling.

Run: uv run python -m unittest tests.test_errors_and_providers -v
"""

import unittest

from pydantic import ValidationError

from app.api.errors import friendly_error
from app.config.settings import Settings
from app.llm.client import FALLBACK_EXCEPTIONS
from app.llm.structured import _is_daily_quota

# Verbatim from a real 429 shown in the UI (org id replaced).
DAILY_429 = (
    "Error code: 429 - {'error': {'message': 'Rate limit reached for model `qwen/qwen3.8-27b` "
    "in organization `org_SECRETID123` service tier `on_demand` on requests per day (RPD): "
    "Limit 100, Used 100, Requested 1. Please try again in 14m24s. Need more tokens? Upgrade to "
    "Dev Tier today at https://console.groq.com/settings/billing', 'type': 'requests', "
    "'code': 'rate_limit_exceeded'}}"
)
MINUTE_429 = (
    "Error code: 429 - {'error': {'message': 'Rate limit reached ... on tokens per minute (TPM): "
    "Limit 8000, Used 7900. Please try again in 9.5s.'}}"
)


class FriendlyErrorTests(unittest.TestCase):
    def test_daily_quota_message_is_clear_and_leaks_nothing(self) -> None:
        msg = friendly_error(RuntimeError(DAILY_429))
        self.assertIn("daily", msg.lower())
        self.assertIn("14m24s", msg)
        for secret in ("org_", "SECRETID", "console.groq.com", "qwen/", "on_demand"):
            self.assertNotIn(secret, msg)

    def test_per_minute_limit(self) -> None:
        msg = friendly_error(RuntimeError(MINUTE_429))
        self.assertIn("rate-limiting", msg)
        self.assertIn("9.5s", msg)

    def test_malformed_model_output_does_not_echo_it(self) -> None:
        err = RuntimeError(
            "Error code: 400 - tool_use_failed: Tool choice is required, but model did not call a tool, "
            "'failed_generation': 'You are ChatGPT, a large language model trained by OpenAI.'"
        )
        msg = friendly_error(err)
        self.assertNotIn("ChatGPT", msg)
        self.assertIn("malformed", msg)

    def test_unknown_error_is_generic(self) -> None:
        msg = friendly_error(ValueError("/home/anu/secret/path exploded"))
        self.assertNotIn("/home/anu", msg)

    def test_permission_denied_points_at_the_key(self) -> None:
        msg = friendly_error(RuntimeError("403 PERMISSION_DENIED. {'error': {'message': 'Permission denied on the service.'}}"))
        self.assertIn("API key", msg)

    def test_gemini_quota_wording(self) -> None:
        msg = friendly_error(RuntimeError("429 RESOURCE_EXHAUSTED: You exceeded your current quota"))
        self.assertIn("limit", msg.lower())


class QuotaDetectionTests(unittest.TestCase):
    def test_daily_detected(self) -> None:
        self.assertTrue(_is_daily_quota(RuntimeError(DAILY_429)))

    def test_per_minute_not_daily(self) -> None:
        self.assertFalse(_is_daily_quota(RuntimeError(MINUTE_429)))


class ProviderConfigTests(unittest.TestCase):
    def _settings(self, **kw) -> Settings:
        return Settings(_env_file=None, **kw)

    def test_groq_default_needs_groq_key(self) -> None:
        with self.assertRaises(ValidationError):
            self._settings(groq_api_key="")

    def test_gemini_primary_needs_gemini_key_not_groq(self) -> None:
        self._settings(llm_provider="gemini", gemini_api_key="k")  # no groq key: fine
        with self.assertRaises(ValidationError):
            self._settings(llm_provider="gemini", groq_api_key="g")

    def test_groq_primary_with_optional_gemini_fallback_key(self) -> None:
        s = self._settings(groq_api_key="g", gemini_api_key="k")
        self.assertEqual(s.llm_provider, "groq")

    def test_fallback_exceptions_cover_both_providers(self) -> None:
        from groq import GroqError

        self.assertIn(GroqError, FALLBACK_EXCEPTIONS)
        from google.genai.errors import APIError

        self.assertIn(APIError, FALLBACK_EXCEPTIONS)



class FallbackWiringTests(unittest.TestCase):
    """call_structured with fake models — proves failover and no-retry behaviour offline."""

    class _Out(__import__("pydantic").BaseModel):
        answer: str

    class _FakeChat:
        def __init__(self, behaviour):
            self.behaviour, self.calls = behaviour, 0

        def with_structured_output(self, schema):
            from langchain_core.runnables import RunnableLambda

            def run(_):
                self.calls += 1
                return self.behaviour()

            return RunnableLambda(run)

    def _patch(self, primary, fallback):
        import app.llm.structured as st

        self._saved = (st.get_llm, st.get_fallback_llm)
        st.get_llm, st.get_fallback_llm = (lambda: primary), (lambda: fallback)
        self.addCleanup(lambda: setattr(st, "get_llm", self._saved[0]))
        self.addCleanup(lambda: setattr(st, "get_fallback_llm", self._saved[1]))
        return st

    def test_daily_quota_fails_over_instantly_to_second_provider(self) -> None:
        import time

        from groq import GroqError

        def boom():
            raise GroqError(DAILY_429)

        primary = self._FakeChat(boom)
        fallback = self._FakeChat(lambda: self._Out(answer="from gemini"))
        st = self._patch(primary, fallback)
        t0 = time.time()
        result = st.call_structured("hi", self._Out)
        self.assertEqual(result.answer, "from gemini")
        self.assertEqual((primary.calls, fallback.calls), (1, 1))
        self.assertLess(time.time() - t0, 5, "must not wait out the 15s retry backoff")

    def test_daily_quota_without_fallback_fails_fast_and_is_not_retried(self) -> None:
        import time

        from groq import GroqError

        from app.llm.structured import DailyQuotaExhausted

        def boom():
            raise GroqError(DAILY_429)

        primary = self._FakeChat(boom)
        st = self._patch(primary, None)
        t0 = time.time()
        with self.assertRaises(DailyQuotaExhausted):
            st.call_structured("hi", self._Out)
        self.assertEqual(primary.calls, 1, "a spent daily quota must not be retried")
        self.assertLess(time.time() - t0, 5)

    def test_healthy_primary_never_touches_fallback(self) -> None:
        primary = self._FakeChat(lambda: self._Out(answer="from groq"))
        fallback = self._FakeChat(lambda: self._Out(answer="from gemini"))
        st = self._patch(primary, fallback)
        self.assertEqual(st.call_structured("hi", self._Out).answer, "from groq")
        self.assertEqual(fallback.calls, 0)


if __name__ == "__main__":
    unittest.main()
