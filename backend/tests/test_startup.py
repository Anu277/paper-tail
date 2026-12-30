import asyncio
import os
import unittest
from unittest import mock


class StartupTests(unittest.TestCase):
    def test_embedding_model_loads_at_startup(self) -> None:
        from app.config.settings import get_settings

        # Importing app.main runs setup_tracing(): keep a real TRACEROOT_API_KEY
        # in .env from sending this test's spans anywhere.
        with mock.patch.dict(os.environ, {"TRACEROOT_API_KEY": ""}):
            get_settings.cache_clear()
            self.addCleanup(get_settings.cache_clear)
            import app.main as main

        with mock.patch.object(main, "get_embeddings") as get_embeddings:

            async def run() -> None:
                async with main.lifespan(main.app):
                    get_embeddings.assert_called_once_with()

            asyncio.run(run())
