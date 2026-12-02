"""Regression tests for the local HTTP transport."""
import http.client
import json
import re
import threading
import unittest
from http.server import ThreadingHTTPServer

from core.http_server import BadRequest, create_handler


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

    def test_unknown_route_returns_404(self):
        status, body = self.request("GET", "/missing")
        self.assertEqual(status, 404)
        self.assertEqual(json.loads(body), {"error": "not found"})


if __name__ == "__main__":
    unittest.main()
