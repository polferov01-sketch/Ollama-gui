"""Управление запуском и завершением приложения.

Модуль координирует жизненный цикл, но не владеет бизнес-логикой движка.
Зависимость от engine передаётся явно, чтобы сохранить совместимость старых
точек входа и упростить проверку последовательности запуска.
"""
import logging
import threading
import webbrowser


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

    def _start_thread(self, target, *, name=None):
        thread = self.thread_factory(target=target, daemon=True, name=name)
        thread.start()
        return thread

    def run(self):
        engine = self.engine
        runtime = engine.create_runtime_context()
        server = None
        browser_timer = None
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
                default_embed_model=engine.DEF["embed_model"],
            )
            logging.info("Запуск локального GUI %s", engine.APP_VERSION)

            if engine.np is None:
                print("ВНИМАНИЕ: не установлен numpy — поиск по документам будет очень медленным. pip install numpy")
            if not engine.HAS_PIL:
                print("ВНИМАНИЕ: не установлен Pillow — предобработка сканов для OCR отключена. pip install Pillow")

            for row in engine.q("SELECT id FROM documents WHERE status IN ('queued','processing')"):
                runtime.document_processor.jobs.put(row["id"])

            self._start_thread(runtime.document_processor.worker, name="document-worker")

            def prewarm_index():
                # Первая полная сборка индекса выполняется в фоне при старте.
                try:
                    import time
                    started = time.time()
                    count = len(engine.index()["ids"])
                    logging.info(
                        "Индекс эмбеддингов построен заранее: %s фрагментов за %.2f с",
                        count, time.time() - started,
                    )
                except Exception:
                    logging.exception("Не удалось заранее построить индекс эмбеддингов")

            self._start_thread(prewarm_index, name="index-prewarm")

            server, port = engine.make_server()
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
                    server.server_close()
                except Exception:
                    logging.exception("Не удалось закрыть HTTP-сервер")
            if lock_acquired:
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
