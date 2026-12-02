"""Unit tests for Ollama request handling, scheduling, and embedding validation."""
import io
import json
import threading
import time
import unittest
import urllib.error

from core.ollama_client import OllamaClient


class FakeResponse:
    def __init__(self, body=b"", chunks=None):
        self.body = body
        self.chunks = list(chunks or [])
        self.closed = False

    def read(self, *args, **kwargs):
        return self.body

    def __iter__(self):
        return iter(self.chunks)

    def close(self):
        self.closed = True


class FakeOpener:
    def __init__(self, response=None, error=None):
        self.response = response or FakeResponse(b"{}")
        self.error = error
        self.calls = []

    def open(self, request, timeout=0):
        self.calls.append((request, timeout))
        if self.error:
            raise self.error
        return self.response


class OllamaClientTests(unittest.TestCase):
    def setUp(self):
        self.settings = {
            "ollama_url": "http://127.0.0.1:11434/",
            "embed_model": "bge-m3",
            "keep_alive": "30m",
        }
        self.response = FakeResponse(b'{"ok": true}')
        self.opener = FakeOpener(self.response)
        self.client = OllamaClient(self.settings, opener=self.opener, lock_wait=0.1)

    def test_request_uses_configured_url_and_releases_lock_on_close(self):
        with self.client.request("/api/tags", t=3) as response:
            self.assertTrue(self.client.lock.held())
            self.assertEqual(json.loads(response.read()), {"ok": True})
            self.assertFalse(self.response.closed)

        self.assertTrue(self.response.closed)
        self.assertFalse(self.client.lock.held())
        request, timeout = self.opener.calls[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:11434/api/tags")
        self.assertEqual(timeout, 3)

    def test_streaming_response_holds_gate_until_context_exit(self):
        response = FakeResponse(chunks=[b'{"message":', b'{"content":"ok"}}'])
        opener = FakeOpener(response)
        client = OllamaClient(self.settings, opener=opener)

        with client.request("/api/chat") as stream:
            self.assertEqual(list(stream), [b'{"message":', b'{"content":"ok"}}'])
            self.assertTrue(client.lock.held())
        self.assertFalse(client.lock.held())
        self.assertTrue(response.closed)

    def test_response_close_is_idempotent(self):
        response = self.client.request("/api/tags")
        response.close()
        response.close()
        self.assertFalse(self.client.lock.held())
        self.assertTrue(self.response.closed)

    def test_lock_false_does_not_acquire_the_gate(self):
        response = self.client.request("/api/tags", lock=False)
        self.assertIs(response, self.response)
        self.assertFalse(self.client.lock.held())
        response.close()

    def test_network_error_releases_gate(self):
        opener = FakeOpener(error=urllib.error.URLError("offline"))
        client = OllamaClient(self.settings, opener=opener)
        with self.assertRaisesRegex(RuntimeError, "Ollama недоступна"):
            client.request("/api/chat")
        self.assertFalse(client.lock.held())

    def test_http_error_releases_gate_and_limits_error_body(self):
        body = b"x" * 500
        error = urllib.error.HTTPError(
            "http://127.0.0.1:11434/api/chat",
            500,
            "server error",
            {},
            io.BytesIO(body),
        )
        client = OllamaClient(self.settings, opener=FakeOpener(error=error))
        with self.assertRaises(RuntimeError) as caught:
            client.request("/api/chat")
        self.assertIn("Ollama 500:", str(caught.exception))
        self.assertLessEqual(len(str(caught.exception).split(": ", 1)[1]), 300)
        self.assertFalse(client.lock.held())

    def test_unexpected_open_error_also_releases_gate(self):
        client = OllamaClient(self.settings, opener=FakeOpener(error=ValueError("bad request")))
        with self.assertRaisesRegex(ValueError, "bad request"):
            client.request("/api/chat")
        self.assertFalse(client.lock.held())

    def test_reentrant_acquisition_supports_existing_outer_lock_pattern(self):
        self.client.acquire(background=False)
        self.assertTrue(self.client.lock.held())
        with self.client.request("/api/chat"):
            self.assertTrue(self.client.lock.held())
        self.assertTrue(self.client.lock.held())
        self.client.lock.release()
        self.assertFalse(self.client.lock.held())

    def test_background_work_yields_to_waiting_interactive_request(self):
        self.client.interactive_waiters[0] = 1
        with self.assertRaisesRegex(RuntimeError, "превышено время ожидания очереди"):
            self.client.acquire(background=True, wait=0.01)
        self.assertFalse(self.client.lock.held())
        self.assertEqual(self.client.interactive_waiters[0], 1)

    def test_interactive_waiter_count_is_restored_after_lock_timeout(self):
        self.client.lock.acquire()
        result = []

        def contend():
            try:
                self.client.acquire(background=False, wait=0.02)
            except RuntimeError as error:
                result.append(str(error))

        worker = threading.Thread(target=contend)
        worker.start()
        deadline = time.time() + 1
        while self.client.interactive_waiters[0] == 0 and time.time() < deadline:
            time.sleep(0.001)
        worker.join(timeout=1)
        self.client.lock.release()

        self.assertFalse(worker.is_alive())
        self.assertEqual(self.client.interactive_waiters[0], 0)
        self.assertTrue(result)
        self.assertIn("превышено время ожидания", result[0])

    def test_embed_batches_requests_and_uses_settings_defaults(self):
        calls = []

        class EmbeddingOpener:
            def open(_self, request, timeout=0):
                payload = json.loads(request.data.decode())
                calls.append(payload)
                vectors = [[float(index), 1.0] for index, _ in enumerate(payload["input"])]
                return FakeResponse(json.dumps({"embeddings": vectors}).encode())

        client = OllamaClient(self.settings, opener=EmbeddingOpener())
        vectors = client.embed(["text"] * 17)
        self.assertEqual(len(vectors), 17)
        self.assertEqual([len(item["input"]) for item in calls], [16, 1])
        self.assertEqual(calls[0]["model"], "bge-m3")
        self.assertEqual(calls[0]["keep_alive"], "30m")

    def test_embed_rejects_missing_and_inconsistent_vectors(self):
        class InvalidEmbeddingOpener:
            def __init__(self, vectors):
                self.vectors = vectors

            def open(self, request, timeout=0):
                return FakeResponse(json.dumps({"embeddings": self.vectors}).encode())

        client = OllamaClient(
            self.settings,
            opener=InvalidEmbeddingOpener([[1.0], [1.0, 2.0]]),
        )
        with self.assertRaisesRegex(RuntimeError, "размерность"):
            client.embed(["one", "two"])

        client = OllamaClient(
            self.settings,
            opener=InvalidEmbeddingOpener([]),
        )
        with self.assertRaisesRegex(RuntimeError, "неполный пакет"):
            client.embed(["one"])

    def test_empty_embedding_input_does_not_send_a_request(self):
        self.assertEqual(self.client.embed([]), [])
        self.assertEqual(self.opener.calls, [])


if __name__ == "__main__":
    unittest.main()
