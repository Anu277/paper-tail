import sys
import unittest
from unittest import mock

import app.observability as obs


class TracedTests(unittest.TestCase):
    def test_plain_call_when_tracing_is_off(self) -> None:
        @obs.traced("step")
        def add(a, b):
            return a + b

        with (
            mock.patch.object(obs, "_enabled", False),
            mock.patch.dict(sys.modules, {"traceroot": None}),
        ):  # importing traceroot would raise: proves it is never touched
            self.assertEqual(add(2, 3), 5)
        self.assertEqual(add.__name__, "add")

    def test_wraps_with_observe_when_tracing_is_on(self) -> None:
        calls = []

        def fake_observe(name, capture_output):
            def decorate(func):
                def run(*args, **kwargs):
                    calls.append((name, capture_output))
                    return func(*args, **kwargs)

                return run

            return decorate

        @obs.traced("load_index", capture_output=False)
        def load():
            return "index"

        with (
            mock.patch.object(obs, "_enabled", True),
            mock.patch("traceroot.observe", fake_observe),
        ):
            self.assertEqual(load(), "index")
            self.assertEqual(load(), "index")
        self.assertEqual(calls, [("load_index", False)] * 2)


class SemanticSearchTests(unittest.TestCase):
    def test_embeds_then_searches_by_vector(self) -> None:
        import app.retrieval.semantic as semantic

        doc = mock.Mock(
            page_content="chunk text",
            metadata={"paper_id": "p1", "chunk_id": "c1", "section": "intro"},
        )
        index = mock.Mock()
        index.similarity_search_by_vector.return_value = [doc]
        embeddings = mock.Mock()
        embeddings.embed_query.return_value = [0.1, 0.2]
        with (
            mock.patch.object(semantic, "load_index", return_value=index),
            mock.patch.object(semantic, "get_embeddings", return_value=embeddings),
        ):
            results = semantic.search("what is rag", k=3)

        embeddings.embed_query.assert_called_once_with("what is rag")
        index.similarity_search_by_vector.assert_called_once_with([0.1, 0.2], k=3)
        self.assertEqual(results[0]["chunk_id"], "c1")
        self.assertEqual(results[0]["source"], "semantic")
