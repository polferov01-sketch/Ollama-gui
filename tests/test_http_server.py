"""Regression tests for the local HTTP transport."""
import http.client
import json
import re
import threading
import unittest
from http.server import ThreadingHTTPServer

from core.http_server import BadRequest, RouteRegistry, create_handler, serialize_by_key


class HttpServerTests(unittest.TestCase):
    def setUp(self):
        routes = [
            ("GET", re.compile(r"/health$"), lambda handler, _match, _query: handler.js({"ok": True})),
            ("POST", re.compile(r"/echo$"), self._echo),
        ]
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), create_handler(routes, 2 * 1024 * 1024))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    @staticmethod
    def _echo(handler, _match, _query):
        payload = handler.jbody()
        handler.js(payload)

    def request(self, method, path, body=None, host="127.0.0.1", headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3)
        request_headers = {"Host": host}
        if headers:
            request_headers.update(headers)
        if body is not None:
            request_headers["Content-Type"] = "application/json"
        connection.request(method, path, body=body, headers=request_headers)
        response = connection.getresponse()
        data = response.read()
        result = (response.status, data)
        connection.close()
        return result

    def test_route_dispatch_and_json_response(self):
        status, body = self.request("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), {"ok": True})

    def test_non_local_host_is_rejected(self):
        status, body = self.request("GET", "/health", host="example.com")
        self.assertEqual(status, 403)
        self.assertIn("localhost", json.loads(body)["error"])

    def test_non_local_origin_is_rejected(self):
        status, _body = self.request(
            "GET", "/health", headers={"Origin": "https://example.com"}
        )
        self.assertEqual(status, 403)

    def test_invalid_json_returns_400(self):
        status, body = self.request("POST", "/echo", body="{")
        self.assertEqual(status, 400)
        self.assertIn("Некорректный JSON", json.loads(body)["error"])


    def test_route_registry_compiles_paths_and_preserves_order(self):
        registry = RouteRegistry()

        @registry.route("GET", r"/first")
        def first(*_args):
            return "first"

        @registry.route("POST", r"/second")
        def second(*_args):
            return "second"

        self.assertEqual(len(registry.routes), 2)
        self.assertEqual(registry.routes[0][0], "GET")
        self.assertTrue(registry.routes[0][1].match("/first"))
        self.assertIs(registry.routes[0][2], first)
        self.assertEqual(registry.routes[1][0], "POST")
        self.assertTrue(registry.routes[1][1].match("/second"))
        self.assertIs(registry.routes[1][2], second)

    def test_route_registry_handler_uses_late_registered_routes(self):
        registry = RouteRegistry()
        handler_class = registry.create_handler(2 * 1024 * 1024)

        @registry.route("GET", r"/late")
        def late(handler, _match, _query):
            handler.js({"registered": "late"})

        server = ThreadingHTTPServer(("127.0.0.1", 0), handler_class)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            connection = http.client.HTTPConnection(
                "127.0.0.1", server.server_address[1], timeout=3
            )
            connection.request("GET", "/late", headers={"Host": "127.0.0.1"})
            response = connection.getresponse()
            body = response.read()
            connection.close()
            self.assertEqual(response.status, 200)
            self.assertEqual(json.loads(body), {"registered": "late"})
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_serialize_by_key_serializes_same_chat_requests(self):
        import time

        state_lock = threading.Lock()
        active = 0
        maximum = 0

        def callback(_handler, _match, _query):
            nonlocal active, maximum
            with state_lock:
                active += 1
                maximum = max(maximum, active)
            time.sleep(0.03)
            with state_lock:
                active -= 1

        wrapped = serialize_by_key(
            lambda _handler, match, _query: match.group(0)
        )(callback)
        barrier = threading.Barrier(3)

        def invoke():
            barrier.wait()
            match = re.match("chat-17", "chat-17")
            wrapped(None, match, {})

        threads = [threading.Thread(target=invoke) for _ in range(2)]
        for thread in threads:
            thread.start()
        barrier.wait()
        for thread in threads:
            thread.join(timeout=2)

        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assertEqual(maximum, 1)

    def test_unknown_route_returns_404(self):
        status, body = self.request("GET", "/missing")
        self.assertEqual(status, 404)
        self.assertEqual(json.loads(body), {"error": "not found"})


if __name__ == "__main__":
    unittest.main()
