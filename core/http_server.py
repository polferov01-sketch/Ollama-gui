"""Локальный HTTP-транспорт и базовый обработчик запросов приложения.

Маршруты и бизнес-логика остаются у вызывающего приложения. Фабрика принимает
реестр маршрутов, чтобы HTTP-слой не импортировал core.engine и не создавал
циклическую зависимость.
"""
import json
import logging
import re
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse





class RouteRegistry:
    """Реестр HTTP-маршрутов: компилирует пути и сохраняет порядок регистрации."""

    def __init__(self):
        self.routes = []

    def route(self, method, path):
        pattern = re.compile(path + "$")

        def register(callback):
            self.routes.append((method, pattern, callback))
            return callback

        return register

    def create_handler(self, max_json_bytes, logger=None):
        """Передаёт обработчику живой список: маршруты регистрируются после создания H."""
        return create_handler(self.routes, max_json_bytes, logger=logger)


def serialize_by_key(key_getter):
    """Сериализует обработчики с одинаковым ключом, не блокируя разные ключи."""
    if not callable(key_getter):
        raise TypeError("key_getter должен быть вызываемым объектом")

    locks = {}
    locks_guard = threading.Lock()

    def decorate(handler):
        def wrapped(request_handler, match, query):
            key = key_getter(request_handler, match, query)
            with locks_guard:
                lock = locks.setdefault(key, threading.RLock())
            with lock:
                return handler(request_handler, match, query)
        return wrapped

    return decorate


class BadRequest(ValueError):
    """Некорректный запрос клиента → HTTP 400."""


class ClientGone(BaseException):
    """Клиент закрыл соединение (например, нажал «Стоп»)."""


def create_handler(routes, max_json_bytes, logger=None):
    """Создаёт HTTP handler для переданного реестра маршрутов.

    Элементы routes имеют формат (HTTP-метод, compiled-regex, callback).
    Callback получает (handler, match, query_params).
    """
    log = logger or logging

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 300  # зависший клиент не держит поток и блокировки бесконечно

        def log_message(self, *args):
            pass

        def js(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def jbody(self):
            """JSON-объект из тела запроса; некорректный JSON → 400, а не 500."""
            raw = self.body()
            try:
                obj = json.loads(raw or b"{}")
            except Exception:
                raise BadRequest("Некорректный JSON в теле запроса")
            if not isinstance(obj, dict):
                raise BadRequest("Ожидался JSON-объект")
            return obj

        def _drain(self):
            """Сбрасывает непрочитанное тело, чтобы keep-alive не смешивал запросы."""
            if getattr(self, "_read", False):
                return
            self._read = True
            try:
                size = int(self.headers.get("Content-Length") or 0)
                if size <= 0:
                    return
                if size > (1 << 20):
                    self.close_connection = True
                    return
                self.rfile.read(size)
            except (ValueError, OSError):
                self.close_connection = True

        def body(self, limit=max_json_bytes):
            self._read = True
            raw_size = self.headers.get("Content-Length")
            if raw_size is None:
                raise ValueError("Отсутствует Content-Length")
            size = int(raw_size)
            if size < 0 or size > limit:
                raise OverflowError(
                    f"Размер запроса превышает лимит {limit // (1024 * 1024)} МБ"
                )
            data = self.rfile.read(size)
            if len(data) != size:
                raise ValueError("Запрос получен не полностью")
            return data

        def body_to(self, path, limit):
            """Принимает тело запроса сразу в файл и считает SHA-256."""
            import hashlib
            self._read = True
            raw_size = self.headers.get("Content-Length")
            if raw_size is None:
                raise ValueError("Отсутствует Content-Length")
            size = int(raw_size)
            if size < 0:
                raise ValueError("Некорректный Content-Length")
            if size > limit:
                if size > (8 << 30):
                    self.close_connection = True
                else:
                    left = size
                    while left > 0:
                        chunk = self.rfile.read(min(1 << 20, left))
                        if not chunk:
                            break
                        left -= len(chunk)
                raise OverflowError(
                    f"Файл больше лимита {limit // (1024 * 1024)} МБ "
                    "(настройка «Макс. размер файла»)"
                )
            digest = hashlib.sha256()
            left = size
            with open(path, "wb") as output:
                while left > 0:
                    chunk = self.rfile.read(min(1 << 20, left))
                    if not chunk:
                        raise ValueError("Запрос получен не полностью")
                    output.write(chunk)
                    digest.update(chunk)
                    left -= len(chunk)
                output.flush()
                import os
                os.fsync(output.fileno())
            return size, digest.hexdigest()

        def go(self):
            self._read = False
            parsed = urlparse(self.path)
            query = {key: values[0] for key, values in parse_qs(parsed.query).items()}
            host_value = (self.headers.get("Host") or "").strip().lower()
            host = (
                host_value[1:host_value.index("]")]
                if host_value.startswith("[") and "]" in host_value
                else host_value.split(":")[0]
            )
            origin = self.headers.get("Origin")
            if host not in ("127.0.0.1", "localhost", "::1") or (
                origin
                and urlparse(origin).hostname not in ("127.0.0.1", "localhost", "::1")
            ):
                self.close_connection = True
                return self.js(
                    {"error": "Запрос отклонён: допустим только доступ с этого компьютера (localhost)."},
                    403,
                )
            for method, pattern, callback in routes:
                match = pattern.match(parsed.path)
                if method == self.command and match:
                    try:
                        return callback(self, match, query)
                    except (BrokenPipeError, ConnectionError, ClientGone):
                        return
                    except BadRequest as exc:
                        try:
                            return self.js({"error": str(exc)}, 400)
                        except Exception:
                            return
                    except OverflowError as exc:
                        try:
                            return self.js({"error": str(exc)}, 413)
                        except Exception:
                            return
                    except TimeoutError as exc:
                        try:
                            return self.js({"error": str(exc) or "Превышено время ожидания"}, 409)
                        except Exception:
                            return
                    except Exception as exc:
                        log.exception("HTTP handler error")
                        try:
                            return self.js({"error": str(exc)}, 500)
                        except Exception:
                            return
                    finally:
                        self._drain()
            self.js({"error": "not found"}, 404)
            self._drain()

        do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = go

    return H


def make_server(handler, default_port, host="127.0.0.1"):
    """Порт из QWEN_PORT или default_port; если занят — пробуем следующие 10. Только локальный адрес."""
    base = int(os.environ.get("QWEN_PORT") or default_port); last = None
    for port in range(base, base + 11):
        try: return ThreadingHTTPServer((host, port), handler), port
        except OSError as e: last = e
    raise SystemExit(f"Не удалось занять порт {base}–{base + 10}: {last}")
