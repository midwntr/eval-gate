from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from evalgate.cache import ResponseCache, cache_key
from evalgate.llm import MockLLM, cached_complete


class CacheTests(unittest.TestCase):
    def test_key_covers_every_input(self) -> None:
        base = cache_key("m", {"temperature": 0}, "prompt", "input")
        self.assertNotEqual(base, cache_key("other", {"temperature": 0}, "prompt", "input"))
        self.assertNotEqual(base, cache_key("m", {"temperature": 1}, "prompt", "input"))
        self.assertNotEqual(base, cache_key("m", {"temperature": 0}, "edited", "input"))
        self.assertNotEqual(base, cache_key("m", {"temperature": 0}, "prompt", "other"))
        self.assertEqual(base, cache_key("m", {"temperature": 0}, "prompt", "input"))

    def test_memory_hit_avoids_model_call(self) -> None:
        client = MockLLM()
        cache = ResponseCache(directory=None)
        first = cached_complete(client, cache, "prompt", "input", {})
        second = cached_complete(client, cache, "prompt", "input", {})
        self.assertEqual(client.calls, 1)
        self.assertFalse(first.cached)
        self.assertTrue(second.cached)
        self.assertEqual(first.text, second.text)
        self.assertEqual(cache.hits, 1)

    def test_file_cache_survives_new_instance(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp) / "cache"
            client = MockLLM()
            first_cache = ResponseCache(directory=directory)
            cached_complete(client, first_cache, "prompt", "input", {})
            second_cache = ResponseCache(directory=directory)
            response = cached_complete(client, second_cache, "prompt", "input", {})
            self.assertTrue(response.cached)
            self.assertEqual(client.calls, 1)
            self.assertEqual(second_cache.hits, 1)

    def test_disabled_cache_never_stores(self) -> None:
        client = MockLLM()
        cache = ResponseCache(directory=None, enabled=False)
        cached_complete(client, cache, "prompt", "input", {})
        cached_complete(client, cache, "prompt", "input", {})
        self.assertEqual(client.calls, 2)
        self.assertEqual(cache.stats()["entries"], 0)


if __name__ == "__main__":
    unittest.main()
