"""Local Ollama HTTP client with prioritized access and streaming-safe locks.

No cloud endpoints, proxies, or external services are configured here.
The settings mapping is shared with the application so runtime setting updates
take effect without recreating the client.
"""
import json
import subprocess
import threading
import time
import urllib.error
import urllib.request


DEFAULT_LOCK_WAIT = 900


class ReentrantGate:
    """Reentrant lock that tracks ownership by the current thread."""

    def __init__(self):
        self._lock = threading.RLock()
        self._thread_local = threading.local()

    def held(self):
        return getattr(self._thread_local, "depth", 0) > 0

    def acquire(self, timeout=-1):
        acquired = self._lock.acquire(timeout=timeout)
        if acquired:
            self._thread_local.depth = getattr(self._thread_local, "depth", 0) + 1
        return acquired

    def release(self):
        self._thread_local.depth = getattr(self._thread_local, "depth", 1) - 1
        self._lock.release()


class LockedResponse:
    """HTTP response that owns the Ollama gate until it is closed."""

    def __init__(self, response, lock):
        self._response = response
        self._lock = lock
        self._released = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False

    def __iter__(self):
        return iter(self._response)

    def read(self, *args, **kwargs):
        return self._response.read(*args, **kwargs)

    def close(self):
        if not self._released:
            self._released = True
            try:
                self._response.close()
            finally:
                self._lock.release()

    def __getattr__(self, name):
        return getattr(self._response, name)


class OllamaClient:
    """Client for a local Ollama server with chat-priority request scheduling."""

    def __init__(self, settings, opener=None, lock_wait=DEFAULT_LOCK_WAIT):
        self.settings = settings
        # Explicitly bypass system proxies; requests use only the configured Ollama URL.
        self.opener = opener or urllib.request.build_opener(
            urllib.request.ProxyHandler({})
        )
        self.lock = ReentrantGate()
        self.lock_wait = lock_wait
        self.interactive_waiters = [0]
        self.interactive_guard = threading.Lock()
        self._ps_cache = {"t": 0.0, "v": None}
        self._gpu_cache = {"t": 0.0, "v": None, "ttl": 5.0}

    def acquire(self, background=False, wait=None):
        """Acquire access; background work waits while an interactive call is queued."""
        if wait is None:
            wait = self.lock_wait
        if self.lock.held():
            self.lock.acquire()
            return

        deadline = time.time() + wait
        if background:
            while self.interactive_waiters[0] > 0:
                if time.time() > deadline:
                    raise RuntimeError("Ollama занята: превышено время ожидания очереди")
                time.sleep(0.2)
        else:
            with self.interactive_guard:
                self.interactive_waiters[0] += 1

        try:
            if not self.lock.acquire(timeout=max(0.0, deadline - time.time())):
                raise RuntimeError(
                    "Ollama занята другим запросом: превышено время ожидания очереди"
                )
        finally:
            if not background:
                with self.interactive_guard:
                    self.interactive_waiters[0] -= 1

    def request(
        self,
        path,
        body=None,
        t=900,
        lock=True,
        background=False,
        wait=None,
    ):
        """Send an API request; locked responses release the gate when closed."""
        request = urllib.request.Request(
            self.settings["ollama_url"].rstrip("/") + path,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        if lock:
            self.acquire(background=background, wait=wait)

        def release_lock():
            if lock:
                self.lock.release()

        try:
            response = self.opener.open(request, timeout=t)
        except urllib.error.HTTPError as error:
            release_lock()
            raise RuntimeError(
                f"Ollama {error.code}: {error.read().decode('utf-8', 'replace')[:300]}"
            ) from error
        except urllib.error.URLError as error:
            release_lock()
            raise RuntimeError(f"Ollama недоступна: {error.reason}") from error
        except BaseException:
            release_lock()
            raise

        return LockedResponse(response, self.lock) if lock else response

    def embed(self, texts, model=None, keep_alive=None, background=False):
        """Request embeddings in batches of 16 and validate every returned vector."""
        model = model or self.settings["embed_model"]
        keep_alive = keep_alive or self.settings["keep_alive"]
        output = []
        dimension = None

        for offset in range(0, len(texts), 16):
            batch_texts = texts[offset:offset + 16]
            payload = {
                "model": model,
                "input": batch_texts,
                "keep_alive": keep_alive,
            }
            with self.request(
                "/api/embed",
                payload,
                background=background,
            ) as response:
                batch = json.loads(response.read()).get("embeddings", [])

            if len(batch) != len(batch_texts):
                raise RuntimeError("Ollama вернула неполный пакет эмбеддингов")
            for vector in batch:
                if not isinstance(vector, list) or not vector:
                    raise RuntimeError("Ollama вернула пустой embedding")
                if dimension is None:
                    dimension = len(vector)
                if len(vector) != dimension:
                    raise RuntimeError("Несовместимая размерность embedding-векторов")
            output.extend(batch)

        return output

    def loaded_models(self):
        """Модели в памяти Ollama по GET /api/ps (поля size, size_vram, context_length — по документации Ollama).
        Показывает реальное размещение GPU/CPU: gpu_pct < 100 значит, что часть модели ушла в оперативную память.
        Кэш 3 с. None — Ollama не ответила; [] — моделей в памяти нет. Не ждёт шлюз генерации (lock=False)."""
        cache = self._ps_cache
        if time.time() - cache["t"] < 3:
            return cache["v"]
        out = None
        try:
            with self.request("/api/ps", t=3, lock=False) as response:
                data = json.loads(response.read())
            out = []
            for x in data.get("models") or []:
                size, vram = int(x.get("size") or 0), int(x.get("size_vram") or 0)
                out.append({"name": x.get("name") or x.get("model") or "?", "size": size, "size_vram": vram,
                            "gpu_pct": round(100 * min(vram, size) / size) if size > 0 else None,
                            "ctx": x.get("context_length")})   # у старых версий Ollama поля может не быть
        except Exception:
            out = None
        cache.update(t=time.time(), v=out)
        return out

    def gpu_info(self):
        """Объём и занятость видеопамяти через nvidia-smi (идёт с драйвером NVIDIA). Нет утилиты или ошибка — None.
        Кэш 5 с; при отсутствии nvidia-smi повторная проверка раз в минуту."""
        cache = self._gpu_cache
        if time.time() - cache["t"] < cache["ttl"]:
            return cache["v"]
        value = None
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, timeout=3,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if result.returncode == 0:
                name, total, used = result.stdout.decode("utf-8", "replace").strip().splitlines()[0].rsplit(",", 2)
                value = {"name": name.strip(), "total_mb": int(total), "used_mb": int(used)}
        except Exception:
            value = None
        cache.update(t=time.time(), v=value, ttl=5.0 if value else 60.0)
        return value
