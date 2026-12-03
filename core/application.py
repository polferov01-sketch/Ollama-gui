"""Управление запуском и завершением приложения.

Модуль координирует жизненный цикл, но не владеет бизнес-логикой движка.
Зависимость от engine передаётся явно, чтобы сохранить совместимость старых
точек входа и упростить проверку последовательности запуска.
"""
import logging
import os
import threading
import webbrowser
from logging.handlers import RotatingFileHandler


_LOG_HANDLER = None


def prepare_runtime(data_dir, log_file):
    """Готовит каталог данных и файловое логирование; безопасно вызывать повторно.
    Вызывается явно при запуске, а не при импорте модулей."""
    global _LOG_HANDLER
    os.makedirs(os.path.join(data_dir, "files"), exist_ok=True)
    if _LOG_HANDLER is None:
        handler = RotatingFileHandler(
            log_file, maxBytes=2_000_000, backupCount=3, encoding="utf-8"
        )
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logging.basicConfig(level=logging.INFO, handlers=[handler])
        _LOG_HANDLER = handler


class SingleInstanceLock:
    """Защита от второго экземпляра: два процесса на одной БД запускали бы по воркеру и портили очередь."""

    def __init__(self, path):
        self.path = path
        self._fh = None

    def acquire(self):
        fh = open(self.path, "a+")
        try:
            if os.name == "nt":
                import msvcrt
                fh.seek(0); msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.close(); return False
        self._fh = fh
        return True

    def release(self):
        """Освобождает межпроцессную блокировку после завершения сервера."""
        if self._fh is not None:
            try:
                self._fh.close()
            finally:
                self._fh = None


class Application:
    """Оркестратор запуска локального GUI."""

    def __init__(
        self,
        engine,
        *,
        thread_factory=threading.Thread,
        timer_factory=threading.Timer,
        browser_open=webbrowser.open,
    ):
        self.engine = engine
        self.thread_factory = thread_factory
        self.timer_factory = timer_factory
        self.browser_open = browser_open

    def _start_thread(self, target, *, name=None, args=()):
        thread = self.thread_factory(target=target, args=args, daemon=True, name=name)
        thread.start()
        return thread

    def run(self):
        engine = self.engine
        runtime = engine.create_runtime_context()
        server = None
        browser_timer = None
        worker_stop = threading.Event()
        worker_thread = None
        prewarm_thread = None
        lock_acquired = False

        try:
            # Каталог нужен для app.lock; остальная подготовка выполняется после блокировки.
            engine.prepare_runtime()
            if not engine.acquire_single_instance():
                raise SystemExit(
                    "Приложение уже запущено (эта база данных используется другим экземпляром)."
                )
            lock_acquired = True

            # Миграции settings.json не выполняются конкурентно двумя процессами.
            runtime.settings_store.migrate()
            runtime.database.backup()
            engine.HAS_FTS5 = runtime.initialize_database(
                extract_identifiers=engine._extract_identifiers,
                make_doc_summary=engine.make_doc_summary,
                compact_sources=engine.compact_sources,
                default_embed_model=runtime.settings_store.defaults["embed_model"],
            )
            logging.info("Запуск локального GUI %s", engine.APP_VERSION)

            if engine.np is None:
                print("ВНИМАНИЕ: не установлен numpy — поиск по документам будет очень медленным. pip install numpy")
            if not engine.HAS_PIL:
                print("ВНИМАНИЕ: не установлен Pillow — предобработка сканов для OCR отключена. pip install Pillow")

            for row in runtime.database.query(
                "SELECT id FROM documents WHERE status IN ('queued','processing')"
            ):
                runtime.document_processor.jobs.put(row["id"])

            worker_thread = self._start_thread(
                runtime.document_processor.worker,
                name="document-worker",
                args=(worker_stop,),
            )

            def prewarm_index():
                # Первая полная сборка индекса выполняется в фоне при старте.
                try:
                    import time
                    started = time.time()
                    count = len(runtime.knowledge_retriever.index()["ids"])
                    logging.info(
                        "Индекс эмбеддингов построен заранее: %s фрагментов за %.2f с",
                        count, time.time() - started,
                    )
                except Exception:
                    logging.exception("Не удалось заранее построить индекс эмбеддингов")

            prewarm_thread = self._start_thread(prewarm_index, name="index-prewarm")

            server, port = engine.make_server()
            # ThreadingHTTPServer normally uses daemon request threads. Make
            # server_close wait for active handlers so no request can enqueue
            # new work after the worker has begun shutting down.
            server.daemon_threads = False
            server.block_on_close = True
            url = f"http://127.0.0.1:{port}"
            print("Интерфейс:", url, "(Ctrl+C — выход)")

            browser_timer = self.timer_factory(1, lambda: self.browser_open(url))
            browser_timer.daemon = True
            browser_timer.start()

            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
        finally:
            if browser_timer is not None:
                browser_timer.cancel()
            if server is not None:
                try:
                    # Закрываем HTTP transport до остановки worker: активные
                    # обработчики запросов успевают завершить постановку задач.
                    server.server_close()
                except Exception:
                    logging.exception("Не удалось закрыть HTTP-сервер")

            worker_stop.set()
            if lock_acquired:
                # Не освобождаем межпроцессную блокировку, пока фоновые потоки ещё
                # могут обращаться к SQLite. Текущая задача завершается, ожидающие
                # persistent jobs будут восстановлены из БД при следующем запуске.
                if worker_thread is not None:
                    worker_thread.join()
                runtime.document_analyzer.wait_for_idle()
                runtime.answer_verification_manager.wait_for_idle()
                if prewarm_thread is not None:
                    prewarm_thread.join()

                release = getattr(engine, "release_single_instance", None)
                if callable(release):
                    release()


def main():
    """Публичная точка запуска; импорт движка откладывается до вызова."""
    from core import engine
    return Application(engine).run()


def run(engine):
    """Совместимый программный запуск с уже импортированным движком."""
    return Application(engine).run()
