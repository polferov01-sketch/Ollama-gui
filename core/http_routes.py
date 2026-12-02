"""HTTP-маршруты для статических ресурсов интерфейса.

Модуль не знает о состоянии приложения: зависимости передаются явно
при регистрации маршрутов.
"""
import os


def register_static_routes(registry, *, load_html, web_root):
    """Регистрирует главную страницу, favicon и локальные web/static ресурсы."""

    @registry.route("GET", "/")
    def index(handler, _match, _query):
        body = load_html().encode()
        handler.send_response(200)
        handler.send_header("Content-Type", "text/html; charset=utf-8")
        handler.send_header("Content-Length", str(len(body)))
        handler.send_header("Cache-Control", "no-cache")
        handler.send_header("X-Content-Type-Options", "nosniff")
        handler.end_headers()
        handler.wfile.write(body)

    @registry.route("GET", "/favicon.ico")
    def favicon(handler, _match, _query):
        handler.send_response(204)
        handler.send_header("Content-Length", "0")
        handler.end_headers()

    @registry.route("GET", r"/static/(app\.js|md\.js|style\.css)")
    def static_asset(handler, match, _query):
        asset = match[1]
        path = os.path.join(web_root, "static", asset)
        with open(path, "rb") as source:
            body = source.read()
        content_type = (
            "application/javascript; charset=utf-8"
            if asset.endswith(".js")
            else "text/css; charset=utf-8"
        )
        handler.send_response(200)
        handler.send_header("Content-Type", content_type)
        handler.send_header("Content-Length", str(len(body)))
        handler.send_header("Cache-Control", "no-cache")
        handler.send_header("X-Content-Type-Options", "nosniff")
        handler.end_headers()
        handler.wfile.write(body)

    return index, favicon, static_asset



def register_settings_routes(registry, *, service):
    """Регистрирует совместимые GET/PUT API настроек через SettingsUpdateService."""

    @registry.route("GET", "/api/settings")
    def get_settings(handler, _match, _query):
        handler.js(service.get_payload())

    @registry.route("PUT", "/api/settings")
    def update_settings(handler, _match, _query):
        payload, status = service.update(handler.jbody())
        handler.js(payload, status)

    return get_settings, update_settings
