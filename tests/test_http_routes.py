"""Tests for isolated static HTTP routes."""
import io
import re
import tempfile
import unittest
from pathlib import Path

from core.http_server import RouteRegistry
from core.http_routes import register_static_routes, register_project_chat_routes


class FakeHandler:
    def __init__(self):
        self.status = None
        self.headers = {}
        self.wfile = io.BytesIO()

    def send_response(self, status):
        self.status = status

    def send_header(self, name, value):
        self.headers[name] = value

    def end_headers(self):
        pass


class StaticHttpRoutesTests(unittest.TestCase):
    def test_registers_three_local_routes(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = RouteRegistry()
            register_static_routes(
                registry, load_html=lambda: "<main>local</main>", web_root=directory
            )
            self.assertEqual(
                [(method, pattern.pattern) for method, pattern, _ in registry.routes],
                [
                    ("GET", "/$"),
                    ("GET", "/favicon.ico$"),
                    ("GET", r"/static/(app\.js|md\.js|style\.css)$"),
                ],
            )

    def test_index_route_preserves_headers_and_body(self):
        registry = RouteRegistry()
        register_static_routes(
            registry, load_html=lambda: "<main>offline</main>", web_root="."
        )
        handler = FakeHandler()
        registry.routes[0][2](handler, re.match("/", "/"), {})
        self.assertEqual(handler.status, 200)
        self.assertEqual(handler.wfile.getvalue(), b"<main>offline</main>")
        self.assertEqual(handler.headers["Cache-Control"], "no-cache")
        self.assertEqual(handler.headers["X-Content-Type-Options"], "nosniff")

    def test_favicon_route_returns_no_content(self):
        registry = RouteRegistry()
        register_static_routes(registry, load_html=lambda: "", web_root=".")
        handler = FakeHandler()
        registry.routes[1][2](handler, re.match("/favicon.ico", "/favicon.ico"), {})
        self.assertEqual(handler.status, 204)
        self.assertEqual(handler.headers["Content-Length"], "0")

    def test_static_asset_is_read_only_from_web_root(self):
        with tempfile.TemporaryDirectory() as directory:
            static = Path(directory) / "static"
            static.mkdir()
            (static / "app.js").write_bytes(b"window.local = true;")
            registry = RouteRegistry()
            register_static_routes(
                registry, load_html=lambda: "", web_root=directory
            )
            handler = FakeHandler()
            match = re.match(r"/static/(app\.js|md\.js|style\.css)", "/static/app.js")
            registry.routes[2][2](handler, match, {})
            self.assertEqual(handler.status, 200)
            self.assertEqual(handler.wfile.getvalue(), b"window.local = true;")
            self.assertEqual(
                handler.headers["Content-Type"], "application/javascript; charset=utf-8"
            )


if __name__ == "__main__":
    unittest.main()


class ProjectChatRouteRegistrationTests(unittest.TestCase):
    def test_registers_project_and_chat_routes_with_numeric_path_patterns(self):
        registry = RouteRegistry()
        register_project_chat_routes(
            registry, query=lambda *_args: [], database=None,
            active_project_id=lambda: 1, default_project_id=lambda: 1,
            meta_set=lambda *_args: None, delete_documents=lambda _ids: 0,
            bump=lambda: None, fix_stats=lambda _mid, raw: raw,
        )
        routes = {(method, pattern.pattern) for method, pattern, _handler in registry.routes}
        self.assertIn(("GET", "/api/projects$​".replace("\u200b", "")), routes)
        self.assertIn(("GET", r"/api/chats/(\d+)$"), routes)
        self.assertIn(("PATCH", r"/api/projects/(\d+)$"), routes)

    def test_project_list_keeps_legacy_payload_shape(self):
        registry = RouteRegistry()
        calls = []
        def query(sql, args=(), write=False):
            calls.append((sql, args, write))
            return [{"id": 1, "name": "По умолчанию", "created": 0}]
        register_project_chat_routes(
            registry, query=query, database=None,
            active_project_id=lambda: 1, default_project_id=lambda: 1,
            meta_set=lambda *_args: None, delete_documents=lambda _ids: 0,
            bump=lambda: None, fix_stats=lambda _mid, raw: raw,
        )
        handler = FakeHandler()
        payload = {}
        handler.js = lambda value, status=200: payload.update(value=value, status=status)
        registry.routes[0][2](handler, None, {})
        self.assertEqual(payload["status"], 200)
        self.assertEqual(payload["value"]["active_id"], 1)
        self.assertEqual(payload["value"]["projects"][0]["name"], "По умолчанию")
        self.assertEqual(len(calls), 1)
